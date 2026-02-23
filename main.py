# ============================================================
#  AULA 02 — AGENTE RAG: LEITURA DE PDFs + CHROMADB + Q&A
# ============================================================
#
#  INSTALAÇÃO (rode isso no terminal antes de executar):
#
#  pip install langchain langchain-openai langchain-community
#  pip install langchain-chroma chromadb pypdf python-dotenv
#
#  ESTRUTURA DE PASTAS ESPERADA:
#
#  aula-02.py          ← este arquivo
#  .env                ← sua OPENAI_API_KEY
#  pdfs/               ← coloque seus PDFs aqui
#    documento1.pdf
#    documento2.pdf
#    ...
#
#  Crie um arquivo .env na mesma pasta com:
#  OPENAI_API_KEY=sk-...sua-chave-aqui...
# ============================================================

import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Carrega a chave da OpenAI do arquivo .env
load_dotenv()


# ============================================================
#  CONFIGURAÇÕES GERAIS
#  Centralize aqui os parâmetros que você pode querer ajustar.
# ============================================================

PASTA_PDFS    = "./pdfs"         # pasta onde estão os PDFs
PASTA_CHROMA  = "./chroma_db"    # onde o ChromaDB vai salvar os dados
CHUNK_SIZE    = 1000             # tamanho de cada pedaço de texto
CHUNK_OVERLAP = 200              # sobreposição entre pedaços (evita perder contexto)
NUM_DOCS      = 3                # quantos trechos relevantes buscar por pergunta


# ============================================================
#  PASSO 1 — CARREGAR OS PDFs
#
#  PyPDFDirectoryLoader lê TODOS os PDFs de uma pasta.
#  Cada página do PDF vira um "Document" com:
#    - page_content: o texto da página
#    - metadata:     nome do arquivo, número da página, etc.
# ============================================================

def carregar_pdfs(pasta: str):
    print(f"\n📂 Carregando PDFs da pasta '{pasta}'...")

    if not os.path.exists(pasta):
        os.makedirs(pasta)
        print(f"   Pasta '{pasta}' criada. Adicione PDFs e rode novamente.")
        exit()

    loader = PyPDFDirectoryLoader(pasta)
    documentos = loader.load()

    if not documentos:
        print("   Nenhum PDF encontrado! Adicione PDFs na pasta e rode novamente.")
        exit()

    print(f"   ✓ {len(documentos)} página(s) carregada(s) de {pasta}")
    return documentos


# ============================================================
#  PASSO 2 — DIVIDIR EM CHUNKS (PEDAÇOS)
#
#  Por que dividir?
#  PDFs podem ter centenas de páginas. O LLM tem limite de tokens.
#  Dividimos o texto em pedaços menores para:
#    1. Enviar só o trecho RELEVANTE para o LLM (economiza tokens)
#    2. Fazer buscas mais precisas
#
#  RecursiveCharacterTextSplitter tenta dividir por:
#    parágrafo → frase → palavra → caractere
#  (da maior unidade para a menor, preservando contexto)
# ============================================================

def dividir_em_chunks(documentos):
    print("\n✂️  Dividindo documentos em chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = splitter.split_documents(documentos)

    print(f"   ✓ {len(chunks)} chunks criados")
    print(f"   ✓ Tamanho médio: ~{CHUNK_SIZE} caracteres por chunk")
    return chunks


# ============================================================
#  PASSO 3 — CRIAR EMBEDDINGS E SALVAR NO CHROMADB
#
#  O que é embedding?
#  Uma representação numérica do SIGNIFICADO de um texto.
#  Textos com significado parecido terão números parecidos.
#  Isso permite buscar por SEMÂNTICA, não só por palavras-chave.
#
#  ChromaDB é o banco de dados que armazena esses vetores.
#  Se já existir um banco salvo, carregamos ele (evita reprocessar).
# ============================================================

def criar_ou_carregar_vectorstore(chunks=None):

    # Se já existe o banco, só carrega (não processa os PDFs de novo)
    if os.path.exists(PASTA_CHROMA) and os.listdir(PASTA_CHROMA):
        print("\n💾 ChromaDB encontrado. Verificando banco existente...")

        vectorstore = Chroma(
            persist_directory=PASTA_CHROMA,
            embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
        )

        total = vectorstore._collection.count()
        if total > 0:
            print(f"   ✓ {total} chunks carregados do banco")
            return vectorstore
        else:
            print("   ⚠️ Banco encontrado mas está vazio. Recriando...")

    # Se não existe, cria do zero
    print("\n🔢 Gerando embeddings e salvando no ChromaDB...")
    print("   (Isso pode demorar alguns minutos na primeira execução)")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
        persist_directory=PASTA_CHROMA,
    )

    print(f"   ✓ {len(chunks)} chunks salvos no ChromaDB em '{PASTA_CHROMA}'")
    return vectorstore


# ============================================================
#  PASSO 4 — CRIAR O CHAIN DE RAG
#
#  O que é RAG? (Retrieval-Augmented Generation)
#  Em vez de o LLM responder só com o que ele "sabe",
#  fazemos assim:
#    1. Busca os trechos mais relevantes no ChromaDB
#    2. Passa esses trechos como CONTEXTO para o LLM
#    3. O LLM responde baseado nesse contexto real
#
#  Resultado: respostas muito mais precisas e baseadas
#  nos SEUS documentos, sem alucinação.
#
#  Fluxo do chain:
#    pergunta
#      → retriever busca chunks relevantes
#      → chunks + pergunta vão pro prompt
#      → LLM gera resposta
#      → parser extrai o texto
# ============================================================

def criar_chain_rag(vectorstore):
    print("\n🔗 Montando o chain RAG...")

    # Retriever: faz a busca semântica no ChromaDB
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": NUM_DOCS}  # retorna os N chunks mais relevantes
    )

    # Modelo de linguagem
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,  # zero = respostas mais factuais e precisas
    )

    # Prompt: instrui o LLM a usar APENAS o contexto fornecido
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """Você é um assistente especializado em responder perguntas 
sobre documentos. Você pode ajudar com Perguntas sobre IA Responsável. Use APENAS as informações do contexto abaixo para responder.

Se a resposta não estiver no contexto, diga:
"Não encontrei essa informação nos documentos disponíveis."

Seja direto e objetivo. Cite o documento de origem quando possível.

CONTEXTO:
{contexto}""",
        ),
        ("human", "{pergunta}"),
    ])

    # Função auxiliar para formatar os chunks recuperados
    def formatar_contexto(docs):
        partes = []
        for i, doc in enumerate(docs, 1):
            arquivo = doc.metadata.get("source", "desconhecido")
            pagina  = doc.metadata.get("page", "?")
            partes.append(
                f"[Trecho {i} — Arquivo: {arquivo} | Página: {pagina}]\n"
                f"{doc.page_content}"
            )
        return "\n\n---\n\n".join(partes)

    # Montando o chain com LCEL (pipe operator)
    chain = (
        {
            "contexto": retriever | formatar_contexto,
            "pergunta": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print("   ✓ Chain RAG pronto!")
    return chain


# ============================================================
#  PASSO 5 — LOOP DE PERGUNTAS E RESPOSTAS
#
#  Abre um input para o usuário digitar perguntas.
#  O agente busca nos documentos e responde.
#  Digite 'sair' para encerrar.
# ============================================================

def loop_perguntas(chain):
    print("\n" + "=" * 60)
    print("🤖 AGENTE RAG PRONTO!")
    print("   Faça perguntas sobre os seus documentos.")
    print("   Digite 'sair' para encerrar.")
    print("=" * 60)

    while True:
        print()
        pergunta = input("Você: ").strip()

        # Encerra o loop
        if pergunta.lower() in ["sair", "exit", "quit", ""]:
            print("\nAté logo! 👋")
            break

        print("\n🔍 Buscando nos documentos...")

        try:
            resposta = chain.invoke(pergunta)
            print(f"\n🤖 Agente:\n{resposta}")

        except Exception as e:
            print(f"\n❌ Erro ao processar pergunta: {e}")


# ============================================================
#  EXECUÇÃO PRINCIPAL
#  Roda tudo em sequência: carrega → processa → responde.
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print(" AULA 02 — AGENTE RAG COM CHROMADB E PDF")
    print("=" * 60)

    # 1. Carregar PDFs
    documentos = carregar_pdfs(PASTA_PDFS)

    # 2. Dividir em chunks
    chunks = dividir_em_chunks(documentos)

    # 3. Criar ou carregar o banco vetorial
    vectorstore = criar_ou_carregar_vectorstore(chunks)

    # 4. Montar o chain RAG
    chain = criar_chain_rag(vectorstore)

    # 5. Iniciar loop de perguntas
    loop_perguntas(chain)