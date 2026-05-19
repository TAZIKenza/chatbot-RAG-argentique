from langchain.agents import create_agent
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.messages import HumanMessage
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_core.tools import create_retriever_tool

load_dotenv(override=True)
chunks = ["Je m’appelle Kenza Tazi, j’ai 22 ans et je suis étudiante à EMSI en filière informatique et data. Passionnée par les nouvelles technologies, je m’intéresse particulièrement à l’intelligence artificielle, au développement web, à la data et aux projets innovants."

"Au cours de mon parcours, j’ai travaillé sur plusieurs projets académiques et personnels, notamment des applications web avec Angular et Django, des tableaux de bord Power BI, ainsi que des projets liés à l’IA et à l’analyse de données. J’aime apprendre de nouvelles technologies et relever des défis qui me permettent de développer mes compétences techniques et personnelles."

"Je suis une personne motivée, curieuse et organisée. J’accorde beaucoup d’importance à l’amélioration continue, au travail en équipe et à la créativité dans la résolution de problèmes. Mon objectif est de construire une carrière dans le domaine de la technologie et de participer à des projets ayant un réel impact."
"En dehors de mes études, j’aime voyager, découvrir de nouvelles cultures et passer du temps avec ma famille et mes amis. Je suis également passionnée par la musique et le sport, ce qui m’aide à maintenir un bon équilibre entre ma vie professionnelle et personnelle."]


embedding_model = OpenAIEmbeddings()

vectore_store = Chroma.from_texts(
    texts=chunks,
    collection_name="CV_tformation",
    embedding=embedding_model
)

retriever = vectore_store.as_retriever()
retriever_tool = create_retriever_tool(
    retriever=retriever,
    name="cv_tool",
    description="get information about ME "
)

@tool
def get_employee_info(name: str):
    """
    Get employee information for a given employee(name,salary,seniority).
    """
    print("get_employee_info tool invoked")
    
    return {
        "name": name,
        "salary": "10000",
        "seniority": "5"
    }

@tool
def send_email(email: str, subject: str, content: str):
    """
    Send an email with subject and content to a given email address.
    """
    print(f"Email sent to {email} with subject {subject} and content {content}")
    
    return f"Email successfully sent to {email}"

llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0
)

agent = create_agent(
    model=llm,
    tools=[get_employee_info, send_email, retriever_tool],
    system_prompt="answer to user query using provided tools"
)

# resp = agent.invoke({
#     "messages": [
#         HumanMessage(content="What is the salary of yassine?")
#     ]
# })

# print(resp["messages"][-1].content)