import nltk
import streamlit as st
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# Downloads necessários do NLTK para português
@st.cache_resource
def download_nltk_data():
    try:
        nltk.download('stopwords', quiet=True)
        nltk.download('rslp', quiet=True)  # Stemmer para português
        nltk.download('punkt', quiet=True)
        return True
    except:
        return False

# Stopwords personalizadas para português brasileiro
CUSTOM_STOPWORDS = {
    'muito', 'mais', 'bem', 'também', 'só', 'ainda', 'já', 'sempre', 
    'nunca', 'aqui', 'ali', 'então', 'assim', 'depois', 'antes',
    'onde', 'quando', 'como', 'porque', 'porquê', 'qual', 'quais',
    'esse', 'essa', 'esses', 'essas', 'aquele', 'aquela', 'aqueles', 'aquelas',
    'meio', 'bastante', 'pouco', 'tanto', 'quanto', 'cada', 'todo', 'toda',
    'todos', 'todas', 'algum', 'alguma', 'alguns', 'algumas', 'nenhum',
    'nenhuma', 'nenhuns', 'nenhumas', 'outro', 'outra', 'outros', 'outras'
}

# Preprocessador de texto para português
@st.cache_data
def preprocess_text_pt(text):
    """Preprocessa o texto em português brasileiro"""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    
    # Remover URLs, menções, hashtags
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    
    # Manter acentos e caracteres especiais do português
    text = re.sub(r'[^\w\sáàâãéèêíîóôõúûçÁÀÂÃÉÈÊÍÎÓÔÕÚÛÇ]', ' ', text)
    
    # Remover números
    text = re.sub(r'\d+', '', text)
    
    # Tokenizar
    tokens = text.split()
    
    # Stopwords em português
    try:
        stop_words = set(stopwords.words('portuguese'))
        stop_words.update(CUSTOM_STOPWORDS)
    except:
        stop_words = CUSTOM_STOPWORDS
    
    # Stemming para português
    stemmer = RSLPStemmer()
    tokens = [
        stemmer.stem(word) for word in tokens 
        if word not in stop_words and len(word) > 2
    ]
    
    return ' '.join(tokens)

# Função para carregar dados de exemplo em português
@st.cache_data
def create_sample_data_pt():
    """Cria dados de exemplo em português brasileiro"""
    texts = [
        "Adorei este filme! História incrível e atuação fantástica.",
        "Produto horrível, não funciona direito. Perda de dinheiro.",
        "Experiência maravilhosa! Recomendo para todos.",
        "Pior livro que já li, completamente chato e sem sentido.",
        "Atendimento excelente, funcionários muito educados.",
        "Comida estava fria e sem sabor. Não volto mais.",
        "Lugar lindo, vale muito a pena visitar!",
        "Serviço péssimo, demorou horas para ser atendido.",
        "Produto de qualidade excepcional, superou expectativas.",
        "Decepcionante, não era o que esperava.",
        "Ambiente acolhedor e preços justos.",
        "Completamente insatisfeito com a compra.",
        "Melhor restaurante da cidade! Comida deliciosa.",
        "Atendimento ruim, funcionários mal educados.",
        "Vale cada centavo, produto excelente!",
        "Não recomendo, experiência frustrante.",
        "Lugar maravilhoso para passar o fim de semana.",
        "Qualidade inferior ao preço cobrado.",
        "Simplesmente perfeito! Voltarei com certeza.",
        "Terrível, não atendem às expectativas mínimas."
    ]
    
    labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    
    return texts, labels

# Função para baixar dataset do Kaggle
def download_kaggle_dataset():
    """Instruções para baixar dataset do Kaggle"""
    st.info("""
    ### 📥 Como baixar datasets em português:
    
    **Opção 1 - Kaggle (Recomendado):**
    1. Acesse: https://www.kaggle.com/datasets/faelk8/portuguese-sentiment-analysis
    2. Clique em "Download" 
    3. Faça upload do arquivo CSV aqui
    
    **Opção 2 - GitHub:**
    1. Acesse: https://github.com/rdenadai/dataset-analise-sentimentos
    2. Baixe os arquivos CSV
    3. Faça upload aqui
    
    **Formato esperado:**
    ```
    text,sentiment
    "Adorei este produto",1
    "Produto péssimo",0
    ```
    """)

# Função para carregar e preprocessar dados
@st.cache_data
def load_and_preprocess_data_pt(file_path=None, use_sample_data=False):
    """Carrega e preprocessa os dados do dataset em português"""
    
    if use_sample_data or file_path is None:
        texts, labels = create_sample_data_pt()
        df = pd.DataFrame({'text': texts, 'sentiment': labels})
    else:
        try:
            df = pd.read_csv(file_path)
            # Tentar diferentes formatos de coluna
            possible_text_cols = ['text', 'review', 'comment', 'comentario', 'texto']
            possible_label_cols = ['sentiment', 'label', 'rating', 'nota', 'classificacao']
            
            text_col = None
            label_col = None
            
            for col in df.columns:
                col_lower = col.lower()
                if col_lower in possible_text_cols and text_col is None:
                    text_col = col
                elif col_lower in possible_label_cols and label_col is None:
                    label_col = col
            
            if text_col is None or label_col is None:
                st.error("Não foi possível identificar as colunas de texto e sentimento.")
                return None, None, None, None
            
            df = df[[text_col, label_col]].rename(columns={
                text_col: 'text', 
                label_col: 'sentiment'
            })
            
        except Exception as e:
            st.error(f"Erro ao carregar o arquivo: {e}")
            return None, None, None, None
    
    # Limpar dados
    df = df.dropna()
    
    # Converter labels para 0 e 1 se necessário
    unique_labels = df['sentiment'].unique()
    if len(unique_labels) > 2:
        # Se tiver ratings (1-5), converter para binário
        df['sentiment'] = (df['sentiment'] >= 3).astype(int)
    elif not all(label in [0, 1] for label in unique_labels):
        # Mapear labels categóricas
        label_mapping = {}
        positive_words = ['positivo', 'positive', 'bom', 'good', '1']
        for label in unique_labels:
            if str(label).lower() in positive_words:
                label_mapping[label] = 1
            else:
                label_mapping[label] = 0
        df['sentiment'] = df['sentiment'].map(label_mapping)
    
    # Preprocessar textos
    df['processed_text'] = df['text'].apply(preprocess_text_pt)
    
    # Remover textos vazios após preprocessamento
    df = df[df['processed_text'].str.len() > 0]
    
    return df['processed_text'].tolist(), df['sentiment'].tolist(), df['text'].tolist(), df

# Função para treinar o modelo
@st.cache_resource
def train_model_pt(processed_texts, labels, model_type='logistic'):
    """Treina o modelo de classificação de sentimentos para português"""
    
    # Vetorização TF-IDF otimizada para português
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        analyzer='word'
    )
    
    X = vectorizer.fit_transform(processed_texts)
    
    # Dividir dados
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Treinar modelo
    if model_type == 'logistic':
        model = LogisticRegression(random_state=42, max_iter=1000, C=1.0)
    else:
        model = MultinomialNB(alpha=1.0)
    
    model.fit(X_train, y_train)
    
    # Avaliar
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    return model, vectorizer, accuracy, X_test, y_test, predictions

# Interface principal
def main():
    st.set_page_config(
        page_title="Análise de Sentimentos - Português",
        page_icon="🇧🇷",
        layout="wide"
    )
    
    st.title("🇧🇷 Análise de Sentimentos em Português Brasileiro")
    st.markdown("*Classificador treinado especificamente para textos em português*")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configurações")
        
        # Download NLTK
        if st.button("📥 Configurar NLTK"):
            with st.spinner("Configurando bibliotecas..."):
                success = download_nltk_data()
                if success:
                    st.success("✅ NLTK configurado!")
                else:
                    st.error("❌ Erro na configuração")
        
        st.markdown("---")
        
        # Opções de dados
        data_option = st.radio(
            "📊 Fonte dos dados:",
            ["Dados de exemplo", "Upload de arquivo", "Baixar dataset"]
        )
        
        if data_option == "Baixar dataset":
            download_kaggle_dataset()
        
        uploaded_file = None
        if data_option == "Upload de arquivo":
            uploaded_file = st.file_uploader(
                "Escolha um arquivo CSV",
                type=['csv'],
                help="Arquivo deve conter colunas 'text' e 'sentiment'"
            )
        
        # Modelo
        model_type = st.selectbox(
            "🤖 Algoritmo:",
            ["logistic", "naive_bayes"],
            format_func=lambda x: "Regressão Logística" if x == "logistic" else "Naive Bayes"
        )
    
    # Processamento dos dados
    use_sample = data_option == "Dados de exemplo"
    file_path = None
    
    if uploaded_file:
        with open("temp_dataset.csv", "wb") as f:
            f.write(uploaded_file.getvalue())
        file_path = "temp_dataset.csv"
    
    # Carregar dados
    with st.spinner("Carregando dados..."):
        processed_texts, labels, original_texts, df = load_and_preprocess_data_pt(
            file_path, use_sample
        )
    
    if processed_texts is None:
        st.error("Erro ao carregar dados.")
        return
    
    # Métricas do dataset
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📄 Total", len(processed_texts))
    with col2:
        st.metric("😊 Positivos", sum(labels))
    with col3:
        st.metric("😠 Negativos", len(labels) - sum(labels))
    with col4:
        balance = sum(labels) / len(labels) * 100
        st.metric("⚖️ Balanceamento", f"{balance:.1f}%")
    
    # Treinar modelo
    if st.button("🚀 Treinar Modelo", type="primary"):
        with st.spinner("Treinando modelo..."):
            model, vectorizer, accuracy, X_test, y_test, predictions = train_model_pt(
                processed_texts, labels, model_type
            )
            
            st.session_state['model'] = model
            st.session_state['vectorizer'] = vectorizer
            st.session_state['accuracy'] = accuracy
            
            st.success(f"✅ Modelo treinado! Acurácia: {accuracy:.3f}")
            
            # Relatório detalhado
            with st.expander("📊 Métricas detalhadas"):
                report = classification_report(y_test, predictions, output_dict=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("😠 Sentimentos Negativos")
                    st.metric("Precision", f"{report['0']['precision']:.3f}") # type: ignore
                    st.metric("Recall", f"{report['0']['recall']:.3f}") # type: ignore
                    st.metric("F1-Score", f"{report['0']['f1-score']:.3f}") # type: ignore
                
                with col2:
                    st.subheader("😊 Sentimentos Positivos")
                    st.metric("Precision", f"{report['1']['precision']:.3f}") # type: ignore
                    st.metric("Recall", f"{report['1']['recall']:.3f}") # type: ignore
                    st.metric("F1-Score", f"{report['1']['f1-score']:.3f}") # type: ignore
    
    st.markdown("---")
    
    # Interface de teste
    st.subheader("🔍 Teste o Classificador")
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Primeiro treine o modelo!")
    else:
        # Exemplos pré-definidos
        examples = [
            "Este produto é fantástico, superou todas as minhas expectativas!",
            "Péssimo atendimento, não recomendo para ninguém.",
            "Lugar maravilhoso, comida deliciosa e preço justo.",
            "Produto de baixa qualidade, chegou danificado.",
            "Experiência incrível, voltarei com certeza!"
        ]
        
        example_choice = st.selectbox(
            "💡 Ou escolha um exemplo:",
            [""] + examples
        )
        
        user_input = st.text_area(
            "Digite um texto em português:",
            value=example_choice,
            placeholder="Ex: Adorei este filme, história emocionante e ótima atuação!",
            height=100
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            analyze_btn = st.button("🎯 Analisar", type="primary")
        
        if analyze_btn and user_input.strip():
            # Preprocessar
            processed = preprocess_text_pt(user_input)
            
            if processed.strip():
                # Predizer
                vectorized = st.session_state['vectorizer'].transform([processed])
                prediction = st.session_state['model'].predict(vectorized)[0]
                probability = st.session_state['model'].predict_proba(vectorized)[0]
                
                # Resultado
                if prediction == 1:
                    st.success(f"### 😊 Sentimento: **POSITIVO**")
                    st.success(f"**Confiança: {probability[1]:.1%}**")
                else:
                    st.error(f"### 😠 Sentimento: **NEGATIVO**")
                    st.error(f"**Confiança: {probability[0]:.1%}**")
                
                # Debug
                with st.expander("🔧 Detalhes do processamento"):
                    st.text(f"Texto original: {user_input}")
                    st.text(f"Texto processado: {processed}")
                    st.text(f"Probabilidades: Negativo={probability[0]:.3f}, Positivo={probability[1]:.3f}")
            else:
                st.warning("Texto não contém palavras válidas após processamento.")
    
    # Visualizar dados
    if df is not None and len(df) > 0:
        with st.expander("👀 Amostra dos dados"):
            st.dataframe(
                df[['text', 'sentiment']].head(10),
                column_config={
                    'text': 'Texto Original',
                    'sentiment': st.column_config.NumberColumn(
                        'Sentimento',
                        format="%d"
                    )
                }
            )

if __name__ == "__main__":
    main()