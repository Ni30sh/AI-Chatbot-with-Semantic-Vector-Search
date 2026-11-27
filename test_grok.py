
from rag_core import init_optional_llm


def main():
    llm = init_optional_llm()

    if llm is None:
        print("Groq initialization failed.")
        return

    try:
        response = llm.invoke("Reply with: Groq connection successful")
        print("Groq response:", response.content)
    except Exception as e:
        print("Groq API request failed:", repr(e))


if __name__ == "__main__":
    main()
