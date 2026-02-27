import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DIRETORIO_GRAFICOS = "graficos"
os.makedirs(DIRETORIO_GRAFICOS, exist_ok=True)

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

@tool
def read_csv(file_path: str) -> str:
    """Lê um arquivo CSV e retorna um resumo das colunas, tipos de dados e valores nulos."""
    try:
        df = pd.read_csv(file_path)
        buffer = [f"Dataset possui {df.shape[0]} linhas e {df.shape[1]} colunas.\nColunas:"]
        for col in df.columns:
            nulos = df[col].isnull().sum()
            tipo = df[col].dtype
            buffer.append(f"- {col} (tipo: {tipo} | nulos: {nulos})")
        
        return "\n".join(buffer)
    except Exception as e:
        return f"Erro ao ler o arquivo: {str(e)}"
    
@tool
def treinar_modelo(file_path: str, target_col: str) -> str:
    """Treina um modelo Random Forest. Faz tratamento automático de nulos, One-Hot Encoding e salva a Matriz de Confusão como imagem."""
    try:
        df = pd.read_csv(file_path)
        
        if target_col not in df.columns:
            return f"Erro: A coluna '{target_col}' não existe."

        X = df.drop(columns=[target_col])
        y = df[target_col]

        for col in X.columns:
            if X[col].dtype in ['int64', 'float64']:
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode()[0]) 

        X = pd.get_dummies(X, drop_first=True)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        clf = RandomForestClassifier(n_estimators=250, class_weight='balanced', random_state=42)
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, clf.predict(X_test))
        
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Matriz de Confusão - Alvo: {target_col}')
        plt.ylabel('Real')
        plt.xlabel('Previsto')
        caminho_matriz = os.path.join(DIRETORIO_GRAFICOS, "matriz_confusao.png")
        plt.savefig(caminho_matriz)
        plt.close()

        importances = clf.feature_importances_
        feature_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False).head(3)
        top_features = ", ".join([f"{idx} ({val:.2f})" for idx, val in feature_imp.items()])

        return f"Modelo treinado com sucesso! Acurácia: {acc*100:.2f}%. Principais variáveis: {top_features}. Matriz de confusão salva em '{caminho_matriz}'."
    except Exception as e:
        return f"Erro ao treinar o modelo: {str(e)}"
    
@tool
def gerar_grafico(file_path: str, coluna_x: str, coluna_y: str = "", tipo: str = "histograma") -> str:
    """Gera um gráfico visual. Use 'tipo'='histograma' para uma coluna, ou 'tipo'='dispersao'/'barras' para cruzar duas colunas (coluna_x e coluna_y)."""
    try:
        df = pd.read_csv(file_path)
        plt.figure(figsize=(10, 6))
        
        nome_arquivo = f"grafico_{tipo}_{coluna_x}.png"
        caminho_img = os.path.join(DIRETORIO_GRAFICOS, nome_arquivo)

        if tipo == "histograma":
            sns.histplot(df[coluna_x], kde=True, color='purple')
            plt.title(f'Distribuição de {coluna_x}')
        elif tipo == "dispersao" and coluna_y:
            sns.scatterplot(data=df, x=coluna_x, y=coluna_y, hue=df.columns[-1])
            plt.title(f'Dispersão: {coluna_x} vs {coluna_y}')
        elif tipo == "barras" and coluna_y:
            sns.barplot(data=df, x=coluna_x, y=coluna_y)
            plt.title(f'Barras: {coluna_x} vs {coluna_y}')
        else:
            return "Erro: Falta a coluna_y ou tipo de gráfico não suportado."
            
        plt.savefig(caminho_img)
        plt.close()
        
        return f"Gráfico do tipo '{tipo}' gerado com sucesso! A imagem foi salva como '{caminho_img}'."
    except Exception as e:
        return f"Erro ao gerar gráfico: {str(e)}"
    
@tool
def gerar_matriz_correlacao(file_path: str) -> str:
    """Gera um mapa de calor (heatmap) com a correlação matemática entre todas as variáveis numéricas do dataset."""
    try:
        df = pd.read_csv(file_path)
        
        # Filtra apenas as colunas que são números (ignora textos)
        df_numerico = df.select_dtypes(include=['int64', 'float64'])
        
        if df_numerico.shape[1] < 2:
            return "Erro: O dataset precisa de pelo menos duas colunas numéricas para calcular a correlação."

        # Calcula a matriz de correlação
        matriz_corr = df_numerico.corr()

        # Desenha o gráfico (Heatmap)
        plt.figure(figsize=(12, 8))
        sns.heatmap(matriz_corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
        plt.title('Mapa de Calor - Matriz de Correlação')
        
        # Salva na nossa pasta protegida
        caminho_img = os.path.join(DIRETORIO_GRAFICOS, "matriz_correlacao.png")
        plt.savefig(caminho_img, bbox_inches='tight')
        plt.close()

        return f"Matriz de correlação gerada com sucesso! A imagem foi salva como '{caminho_img}'. Use esse fato para explicar ao usuário quais variáveis estão mais conectadas."
    except Exception as e:
        return f"Erro ao gerar a matriz de correlação: {str(e)}"
    
@tool
def gerar_clusters(file_path: str, coluna_x: str, coluna_y: str, n_clusters: int = 3) -> str:
    """Agrupa os dados usando o algoritmo K-Means e gera um gráfico de dispersão colorido.
    Requer duas colunas numéricas (coluna_x e coluna_y) para cruzar visualmente, e a quantidade de grupos (n_clusters)."""
    try:
        df = pd.read_csv(file_path)

        # 1. Validação básica
        if coluna_x not in df.columns or coluna_y not in df.columns:
            return f"Erro: As colunas '{coluna_x}' ou '{coluna_y}' não existem no dataset."

        # 2. Pegar apenas números e preencher vazios com a mediana
        df_numerico = df.select_dtypes(include=['int64', 'float64'])
        df_numerico = df_numerico.fillna(df_numerico.median())

        if df_numerico.shape[1] < 2:
            return "Erro: O dataset precisa de pelo menos duas numéricas para clusterização."

        # 3. Padronizar os dados (Regra de Ouro para o K-Means funcionar direito)
        scaler = StandardScaler()
        dados_escalados = scaler.fit_transform(df_numerico)

        # 4. Treinar o modelo e prever os grupos
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        df['Cluster'] = kmeans.fit_predict(dados_escalados)

        # 5. Desenhar o gráfico de dispersão separando por cores (hue='Cluster')
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=df, x=coluna_x, y=coluna_y, hue='Cluster', palette='viridis', s=100)
        plt.title(f'Clusterização K-Means ({n_clusters} Grupos) - {coluna_x} vs {coluna_y}')

        # 6. Salvar imagem protegida na pasta
        nome_arquivo = f"grafico_clusters_{coluna_x}_vs_{coluna_y}.png"
        caminho_img = os.path.join(DIRETORIO_GRAFICOS, nome_arquivo)
        plt.savefig(caminho_img, bbox_inches='tight')
        plt.close()

        # 7. Retornar um resumo das médias para o Agente conseguir dar insights
        medias = df.groupby('Cluster')[[coluna_x, coluna_y]].mean().round(2).to_dict()

        return f"Clusterização com {n_clusters} grupos criada! Imagem salva como '{caminho_img}'. As médias de cada grupo foram: {medias}. Use esses dados numéricos para explicar ao usuário o que cada cluster representa."
    except Exception as e:
        return f"Erro ao gerar os clusters: {str(e)}"
    
@tool
def gerar_relatorio(conteudo: str, nome_arquivo: str = "relatorio_final.md") -> str:
    """Salva todas as conclusões da IA, métricas e caminhos dos gráficos em um documento Markdown (.md)."""
    try:
        # Vamos salvar na raiz do projeto para ficar fácil de ler
        with open(nome_arquivo, "w", encoding="utf-8") as arquivo:
            arquivo.write(conteudo)
            
        return f"Relatório salvo com sucesso como '{nome_arquivo}'. Avise o usuário que o documento está pronto."
    except Exception as e:
        return f"Erro ao salvar o relatório: {str(e)}"
            
            
tools = [read_csv, treinar_modelo, gerar_grafico, gerar_matriz_correlacao, gerar_clusters, gerar_relatorio]
llm_com_tools = llm.bind_tools(tools)
node_ferramentas = ToolNode(tools)

def chamar_agente(state: MessagesState):
    """Nó que chama o LLM para decidir o que fazer."""
    mensagens = state["messages"]
    resposta = llm_com_tools.invoke(mensagens)
    return {"messages": [resposta]}

def verificar_ferramentas(state: MessagesState):
    """Roteador: decide se o LLM quer usar a ferramenta ou se já terminou."""
    ultima_mensagem = state["messages"][-1]
    if ultima_mensagem.tool_calls:
        return "tools"
    return END

grafo = StateGraph(MessagesState)

grafo.add_node("agente", chamar_agente)
grafo.add_node("tools", node_ferramentas)
grafo.add_edge(START, "agente")
grafo.add_conditional_edges("agente", verificar_ferramentas, {"tools": "tools", END: END})
grafo.add_edge("tools", "agente")

agente_compilado = grafo.compile()

app = FastAPI(title="Agente de Análise de Dados")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/graficos", StaticFiles(directory=DIRETORIO_GRAFICOS), name="graficos")

class RequestBody(BaseModel):
    mensagens: str
    file_path: str

@app.post("/chat")
async def chat(req: RequestBody):
    prompt_sistema = SystemMessage(
        content=(
            f"Você é um Cientista de Dados Sênior trabalhando com o arquivo '{req.file_path}'. "
            "ATENÇÃO: Você tem ferramentas reais acopladas! NUNCA diga que não consegue executar algo. "
            "1. Analisar dados: use 'read_csv'. "
            "2. Treinar modelos: use 'treinar_modelo_rf'. "
            "3. Visualizar dados únicos: use 'gerar_grafico'. "
            "4. Descobrir relações entre os dados: use 'gerar_matriz_correlacao'. "
            "5. Agrupar dados por similaridade: use 'gerar_clusters'. "
            "6. Documentar: use 'gerar_relatorio' para salvar suas conclusões. OBRIGATÓRIO: Você DEVE exibir as imagens geradas dentro do relatório usando a sintaxe Markdown exata: ![Nome](http://localhost:8000/graficos/nome_do_arquivo.png). "
            "Sempre use as ferramentas. Responda informando os resultados e o nome do arquivo de imagem salvo."
        )
    )
    
    inputs = {"messages": [prompt_sistema, HumanMessage(content=req.mensagens)]}

    resultado = agente_compilado.invoke(inputs)

    resposta_final = resultado["messages"][-1].content

    return {"resposta": resposta_final}