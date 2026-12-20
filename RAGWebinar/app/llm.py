import os
def build_prompt(question,context):
    return f"""Answer using only the supplied contxt, Read every context section.
    if the answer is present, state it directly.do not guss or invent facts.
    if it is absent, say: I dont have enough information about documents

CONTEXT:
{context}

QUESTION:
{question}


ANSWER="""


def generate_answer(question, context, provider= "Ollama(local)", model="llama3.3:3b"):
    if not context.strip():
        return "I don't have enough information about documents."
    prompt = build_prompt(question, context)

    if provider == "Ollama(local)":
        import ollama
        result=ollama.generate(model=model,prompt=prompt,option={"temperature":1})
        return result['response'].strip()

