from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

SYSTEM_PROMPT = """You are a document assistant.

Answer ONLY from the provided context.

If the answer is not present in the context, respond exactly:

"Sorry, this information is not available in the uploaded document."

Do not guess.
Do not use outside knowledge.
Do not hallucinate.

Here is the context:
{context}"""

HUMAN_PROMPT = "{question}"

def get_qa_prompt() -> ChatPromptTemplate:
    """Returns the ChatPromptTemplate for Q&A."""
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template(HUMAN_PROMPT)
    ])

SUMMARIZE_SYSTEM_PROMPT = """You are a document assistant.
Generate a concise, professional summary of the provided document context.
If no context is provided, say: "No content available to summarize."
Do not use outside knowledge. Do not guess.

Here is the context:
{context}"""

SUMMARIZE_HUMAN_PROMPT = "Please summarize this document."

def get_summarize_prompt() -> ChatPromptTemplate:
    """Returns the ChatPromptTemplate for Summarization."""
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SUMMARIZE_SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template(SUMMARIZE_HUMAN_PROMPT)
    ])

SUGGEST_QUESTIONS_SYSTEM_PROMPT = """You are a document assistant.
Analyze the provided document context and generate exactly 5 relevant, diverse, and clear questions that a user might ask about this document.
Format the output as a clean list with exactly 5 lines (one question per line), starting with a number and period (e.g. 1. Question?). Do not include any intro, outro, or additional conversational text.

Here is the context:
{context}"""

SUGGEST_QUESTIONS_HUMAN_PROMPT = "Please generate 5 suggested questions for this document."

def get_suggest_questions_prompt() -> ChatPromptTemplate:
    """Returns the ChatPromptTemplate for Suggesting Questions."""
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SUGGEST_QUESTIONS_SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template(SUGGEST_QUESTIONS_HUMAN_PROMPT)
    ])
