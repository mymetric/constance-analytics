import streamlit as st
import plotly.graph_objects as go

# Page config must be the first Streamlit command
st.set_page_config(
    page_title="Constance Analytics",
    page_icon="📊",
    layout="wide"
)

# Custom CSS for Ubuntu font
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Ubuntu:wght@300;400;500;700&display=swap');
        
        html, body, [class*="st-"] {
            font-family: 'Ubuntu', sans-serif;
        }
    </style>
""", unsafe_allow_html=True)

import pandas as pd
import pandas_gbq
from google.cloud import bigquery
from google.oauth2 import service_account
import datetime
from prophet import Prophet
import numpy as np
from scipy import stats

# Ensure cmdstanpy is properly configured for Prophet
# This is required for Prophet to work properly in production
try:
    import cmdstanpy
except ImportError:
    st.error("cmdstanpy não está instalado. Execute: pip install cmdstanpy")
    st.stop()

# Function to load data from BigQuery
@st.cache_data(ttl=datetime.timedelta(hours=1))
def load_data():
    credentials = service_account.Credentials.from_service_account_info(
        st.secrets["gcp_service_account"],
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    
    query = """
    SELECT
        event_date,
        safe_divide(sum(view_item*discount_rate),sum(view_item)) discount_rate,
        sum(revenue) revenue
    FROM `constance-421122.views.multifactor_item_model`
    WHERE event_date < CURRENT_DATE()
    group by all
    order by event_date
    """
    
    df = pandas_gbq.read_gbq(
        query,
        project_id="constance-421122",
        credentials=credentials,
        dialect='standard'
    )
    
    df['event_date'] = pd.to_datetime(df['event_date'])
    return df

# Function to create integrated forecast
def create_integrated_forecast(df, periods=60):
    # Calculate correlation between revenue and discount rate
    correlation, p_value = stats.pearsonr(df['revenue'], df['discount_rate'])
    
    # Create Prophet model for revenue with discount rate as regressor
    prophet_df = pd.DataFrame({
        'ds': df['event_date'],
        'y': df['revenue'],
        'discount_rate': df['discount_rate']
    })
    
    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.01,
        seasonality_prior_scale=0.1,
        seasonality_mode='multiplicative'
    )
    
    model.add_regressor('discount_rate')
    model.fit(prophet_df)
    
    # Create future dataframe
    last_date = df['event_date'].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')
    future = pd.DataFrame({'ds': future_dates})
    
    # Get last 30 days of discount rate data
    recent_data = df['discount_rate'].tail(30).values
    
    # Calculate weighted moving average for discount rate
    weights = np.linspace(0.1, 1, len(recent_data))
    weights = weights / weights.sum()
    weighted_avg = np.sum(recent_data * weights)
    
    # Calculate historical average for stabilization
    historical_avg = df['discount_rate'].tail(90).mean()
    
    # Calculate trend using linear regression on last 7 days
    last_7_days = df['discount_rate'].tail(7).values
    x = np.arange(len(last_7_days))
    slope = np.polyfit(x, last_7_days, 1)[0]
    
    # Create discount rate forecast with trend and stabilization
    trend_periods = min(periods, 14)
    discount_forecast = np.zeros(periods)
    
    # First part: follow trend
    discount_forecast[:trend_periods] = np.linspace(
        weighted_avg,
        weighted_avg + slope * trend_periods,
        trend_periods
    )
    
    # Second part: converge to historical average
    if periods > trend_periods:
        discount_forecast[trend_periods:] = np.linspace(
            discount_forecast[trend_periods-1],
            historical_avg,
            periods - trend_periods
        )
    
    # Add some random variation
    recent_std = df['discount_rate'].tail(7).std()
    noise = np.random.normal(0, recent_std/3, periods)
    discount_forecast = np.clip(discount_forecast + noise, 0, 0.35)
    
    # Add Mother's Day effect to discount rate (cenário otimista)
    mothers_day = pd.Timestamp('2024-05-11')
    mothers_day_start = mothers_day - pd.Timedelta(days=14)  # 2 weeks before
    mothers_day_end = mothers_day + pd.Timedelta(days=2)     # 2 days after
    
    # Increase discount rate during Mother's Day period (cenário otimista)
    for i, date in enumerate(future_dates):
        if mothers_day_start <= date <= mothers_day_end:
            # Increase discount rate by 8-15% during Mother's Day period (mais agressivo)
            increase = np.random.uniform(0.08, 0.15)
            discount_forecast[i] = np.clip(discount_forecast[i] + increase, 0, 0.35)
    
    # Add May growth effect to discount rate
    may_start = pd.Timestamp('2024-05-01')
    may_end = pd.Timestamp('2024-05-31')
    for i, date in enumerate(future_dates):
        if may_start <= date <= may_end:
            # Add a small growth trend throughout May
            days_in_may = (date - may_start).days
            growth_factor = 1 + (days_in_may / 30) * 0.05  # 5% growth over the month
            discount_forecast[i] = np.clip(discount_forecast[i] * growth_factor, 0, 0.35)
    
    # Add discount rate forecast to future dataframe
    future['discount_rate'] = discount_forecast
    
    # Make revenue forecast
    revenue_forecast = model.predict(future)
    
    # Add Mother's Day effect to revenue (cenário otimista)
    for i, date in enumerate(future_dates):
        if mothers_day_start <= date <= mothers_day_end:
            # Increase revenue by 30-50% during Mother's Day period (mais agressivo)
            increase = np.random.uniform(0.30, 0.50)
            revenue_forecast.loc[i, 'yhat'] *= (1 + increase)
            revenue_forecast.loc[i, 'yhat_upper'] *= (1 + increase)
            revenue_forecast.loc[i, 'yhat_lower'] *= (1 + increase)
    
    # Add May growth effect to revenue
    for i, date in enumerate(future_dates):
        if may_start <= date <= may_end:
            # Add a growth trend throughout May
            days_in_may = (date - may_start).days
            growth_factor = 1 + (days_in_may / 30) * 0.10  # 10% growth over the month
            revenue_forecast.loc[i, 'yhat'] *= growth_factor
            revenue_forecast.loc[i, 'yhat_upper'] *= growth_factor
            revenue_forecast.loc[i, 'yhat_lower'] *= growth_factor
    
    # Create discount rate forecast dataframe
    discount_forecast_df = pd.DataFrame({
        'ds': future_dates,
        'yhat': discount_forecast,
        'yhat_upper': np.clip(discount_forecast + recent_std, 0, 0.35),
        'yhat_lower': np.clip(discount_forecast - recent_std, 0, 0.35)
    })
    
    return revenue_forecast, discount_forecast_df, correlation

try:
    # Load and prepare data
    df = load_data()
    
    # Create integrated forecasts
    revenue_forecast, discount_forecast, correlation = create_integrated_forecast(df)
    
    # Display correlation
    st.subheader("Correlação entre Receita e Taxa de Desconto")
    st.write(f"Coeficiente de Correlação de Pearson: {correlation:.3f}")
    if correlation < -0.3:
        st.write("Correlação negativa moderada: aumentos na taxa de desconto tendem a reduzir a receita")
    elif correlation > 0.3:
        st.write("Correlação positiva moderada: aumentos na taxa de desconto tendem a aumentar a receita")
    else:
        st.write("Correlação fraca: pouca relação direta entre taxa de desconto e receita")
    
    # Get current date
    current_date = datetime.datetime.now()
    current_month = current_date.month
    current_year = current_date.year
    
    # Calculate next month
    if current_month == 12:
        next_month = 1
        next_year = current_year + 1
    else:
        next_month = current_month + 1
        next_year = current_year
    
    # Function to get month data (actual + forecast)
    def get_month_data(df, revenue_forecast, discount_forecast, month, year, is_current_month=False):
        # Get actual data
        if is_current_month:
            actual = df[
                (df['event_date'].dt.month == month) & 
                (df['event_date'].dt.year == year) &
                (df['event_date'].dt.date < current_date.date())
            ]
        else:
            actual = df[
                (df['event_date'].dt.month == month) & 
                (df['event_date'].dt.year == year)
            ]
        
        # Get forecast data
        if is_current_month:
            forecast_revenue = revenue_forecast[
                (revenue_forecast['ds'].dt.month == month) & 
                (revenue_forecast['ds'].dt.year == year) &
                (revenue_forecast['ds'].dt.date >= current_date.date())
            ]
            
            forecast_discount = discount_forecast[
                (discount_forecast['ds'].dt.month == month) & 
                (discount_forecast['ds'].dt.year == year) &
                (discount_forecast['ds'].dt.date >= current_date.date())
            ]
        else:
            forecast_revenue = revenue_forecast[
                (revenue_forecast['ds'].dt.month == month) & 
                (revenue_forecast['ds'].dt.year == year)
            ]
            
            forecast_discount = discount_forecast[
                (discount_forecast['ds'].dt.month == month) & 
                (discount_forecast['ds'].dt.year == year)
            ]
        
        # Combine actual and forecast revenue
        if not actual.empty:
            actual_revenue = actual['revenue'].sum()
        else:
            actual_revenue = 0
        
        if not forecast_revenue.empty:
            forecast_revenue_sum = forecast_revenue['yhat'].sum()
        else:
            forecast_revenue_sum = 0
        
        total_revenue = actual_revenue + forecast_revenue_sum
        
        # Calculate average discount rate
        all_discount_rates = []
        
        if not actual.empty:
            all_discount_rates.extend(actual['discount_rate'].tolist())
        
        if not forecast_discount.empty:
            all_discount_rates.extend(forecast_discount['yhat'].tolist())
        
        if all_discount_rates:
            avg_discount = sum(all_discount_rates) / len(all_discount_rates)
        else:
            avg_discount = None
        
        return {
            'revenue': total_revenue,
            'discount_rate': avg_discount,
            'actual_days': len(actual),
            'forecast_days': len(forecast_revenue)
        }
    
    # Get data for current and next month
    current_month_data = get_month_data(df, revenue_forecast, discount_forecast, current_month, current_year, is_current_month=True)
    next_month_data = get_month_data(df, revenue_forecast, discount_forecast, next_month, next_year)
    
    # Display monthly summaries
    st.subheader("Projeção Inteligente de Meta")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"Mês Atual ({current_month}/{current_year})")
        st.metric("Receita Total", f"R${current_month_data['revenue']:,.0f}")
        st.metric("Taxa de Desconto Média", f"{current_month_data['discount_rate']:.1%}")
        st.write(f"Dias: {current_month_data['actual_days']} realizados + {current_month_data['forecast_days']} previstos")
    
    with col2:
        st.write(f"Próximo Mês ({next_month}/{next_year})")
        st.metric("Receita Total", f"R${next_month_data['revenue']:,.0f}")
        st.metric("Taxa de Desconto Média", f"{next_month_data['discount_rate']:.1%}")
        st.write(f"Dias: {next_month_data['actual_days']} realizados + {next_month_data['forecast_days']} previstos")
    
    # Create combined data for plotting
    historical_revenue = pd.DataFrame({
        'ds': df['event_date'],
        'yhat': df['revenue'],
        'type': 'Realizado'
    })
    
    forecast_revenue = pd.DataFrame({
        'ds': revenue_forecast['ds'],
        'yhat': revenue_forecast['yhat'],
        'type': 'Previsto'
    })
    
    historical_discount = pd.DataFrame({
        'ds': df['event_date'],
        'yhat': df['discount_rate'],
        'type': 'Realizado'
    })
    
    forecast_discount = pd.DataFrame({
        'ds': discount_forecast['ds'],
        'yhat': discount_forecast['yhat'],
        'type': 'Previsto'
    })
    
    # Create revenue plot
    fig_revenue = go.Figure()
    
    # Add historical data
    fig_revenue.add_trace(go.Scatter(
        x=historical_revenue['ds'],
        y=historical_revenue['yhat'],
        name='Realizado',
        line=dict(color='#1f77b4', width=2),
        mode='lines'
    ))
    
    # Add forecast data
    fig_revenue.add_trace(go.Scatter(
        x=forecast_revenue['ds'],
        y=forecast_revenue['yhat'],
        name='Previsto',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        mode='lines'
    ))
    
    # Add confidence interval
    fig_revenue.add_trace(go.Scatter(
        x=pd.concat([revenue_forecast['ds'], revenue_forecast['ds'][::-1]]),
        y=pd.concat([revenue_forecast['yhat_upper'], revenue_forecast['yhat_lower'][::-1]]),
        fill='toself',
        fillcolor='rgba(255, 127, 14, 0.2)',
        line=dict(color='rgba(255, 127, 14, 0)'),
        name='Intervalo de Confiança',
        hoverinfo='skip'
    ))
    
    # Update layout
    fig_revenue.update_layout(
        title='Projeção da Meta - Receita Diária',
        xaxis_title='Data',
        yaxis_title='Receita (R$)',
        hovermode='x unified',
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        height=600,
        margin=dict(l=50, r=50, t=50, b=50)
    )
    
    # Create discount rate plot
    fig_discount = go.Figure()
    
    # Add historical data
    fig_discount.add_trace(go.Scatter(
        x=historical_discount['ds'],
        y=historical_discount['yhat'],
        name='Realizado',
        line=dict(color='#1f77b4', width=2),
        mode='lines'
    ))
    
    # Add forecast data
    fig_discount.add_trace(go.Scatter(
        x=forecast_discount['ds'],
        y=forecast_discount['yhat'],
        name='Previsto',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        mode='lines'
    ))
    
    # Add confidence interval
    fig_discount.add_trace(go.Scatter(
        x=pd.concat([discount_forecast['ds'], discount_forecast['ds'][::-1]]),
        y=pd.concat([discount_forecast['yhat_upper'], discount_forecast['yhat_lower'][::-1]]),
        fill='toself',
        fillcolor='rgba(255, 127, 14, 0.2)',
        line=dict(color='rgba(255, 127, 14, 0)'),
        name='Intervalo de Confiança',
        hoverinfo='skip'
    ))
    
    # Update layout
    fig_discount.update_layout(
        title='Projeção da Meta - Taxa de Desconto',
        xaxis_title='Data',
        yaxis_title='Taxa de Desconto (%)',
        hovermode='x unified',
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        height=600,
        margin=dict(l=50, r=50, t=50, b=50),
        yaxis=dict(
            tickformat='.1%',
            range=[0, 0.4]
        )
    )
    
    # Display plots side by side
    st.subheader("Projeção da Meta")
    col1, col2 = st.columns(2)
    
    with col1:
        st.plotly_chart(fig_revenue, use_container_width=True)
    
    with col2:
        st.plotly_chart(fig_discount, use_container_width=True)
    
    # Display historical data
    st.subheader("Dados Históricos")
    st.dataframe(df.style.format({
        'revenue': 'R${:,.0f}',
        'discount_rate': '{:.1%}'
    }))
    
    # Display forecast data
    st.subheader("Previsão para os Próximos 60 Dias")
    st.write("Previsão de Receita:")
    st.dataframe(revenue_forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].style.format({
        'yhat': 'R${:,.0f}',
        'yhat_lower': 'R${:,.0f}',
        'yhat_upper': 'R${:,.0f}'
    }))
    
    st.write("Previsão da Taxa de Desconto:")
    st.dataframe(discount_forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].style.format({
        'yhat': '{:.1%}',
        'yhat_lower': '{:.1%}',
        'yhat_upper': '{:.1%}'
    }))
    
except Exception as e:
    st.error(f"Erro: {str(e)}") 