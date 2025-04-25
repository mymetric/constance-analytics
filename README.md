# Constance Analytics

Dashboard de análise e projeção de receita e taxa de desconto para a Constance.

## Funcionalidades

- Visualização de dados históricos de receita e taxa de desconto
- Projeção inteligente para os próximos 60 dias
- Análise de correlação entre receita e taxa de desconto
- Previsão sazonal para períodos especiais (ex: Dia das Mães)
- Visualização interativa dos dados

## Requisitos

- Python 3.8+
- Streamlit
- Pandas
- Prophet
- Google Cloud BigQuery
- Plotly

## Instalação

1. Clone o repositório:
```bash
git clone https://github.com/seu-usuario/constance.git
cd constance
```

2. Instale as dependências:
```bash
pip install -r requirements.txt
```

3. Configure as credenciais do Google Cloud:
- Crie um arquivo `.streamlit/secrets.toml` com suas credenciais do BigQuery

4. Execute o app:
```bash
streamlit run app.py
```

## Estrutura do Projeto

- `app.py`: Aplicação principal
- `requirements.txt`: Dependências do projeto
- `.streamlit/secrets.toml`: Configurações e credenciais

## Contribuição

1. Faça um fork do projeto
2. Crie uma branch para sua feature (`git checkout -b feature/nova-feature`)
3. Commit suas mudanças (`git commit -m 'Adiciona nova feature'`)
4. Push para a branch (`git push origin feature/nova-feature`)
5. Abra um Pull Request

## Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes. 