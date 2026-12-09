\# Enterprise Customer Support Intelligence System



An AI-powered enterprise customer support application built using \*\*Generative AI, Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), Hybrid Search, and Prompt Engineering\*\*.



The system intelligently answers customer queries using company knowledge bases and policy documents, helping deliver accurate, context-aware, and relevant customer support responses.



\---



\## Project Overview



The Enterprise Customer Support Intelligence System is designed to automate customer support operations using modern AI technologies.



It retrieves relevant information from company policy documents and uses an LLM to generate contextual responses to customer questions.



The application supports customer queries related to:



\- Payment issues

\- Refund policies

\- Delivery problems

\- Return policies

\- Account-related issues

\- Subscription policies



\## Key Features



\- \*\*Retrieval-Augmented Generation (RAG):\*\* Retrieves relevant knowledge from enterprise documents before generating answers.

\- \*\*Hybrid Retrieval:\*\* Combines keyword-based BM25 retrieval with semantic vector search.

\- \*\*Vector Database:\*\* Uses ChromaDB for document embedding storage and similarity search.

\- \*\*Prompt Engineering:\*\* Supports structured prompts and few-shot prompting.

\- \*\*LLM Integration:\*\* Generates context-aware customer support responses.

\- \*\*Document Processing:\*\* Loads and processes Markdown knowledge-base documents.

\- \*\*FastAPI Backend:\*\* Provides REST API endpoints for customer queries.

\- \*\*Streamlit Frontend:\*\* Provides an interactive customer support interface.

\- \*\*Command-Line Interface:\*\* Supports direct execution of customer queries.



\## Technology Stack



| Category | Technologies |

|---|---|

| Programming Language | Python |

| Generative AI | LLMs, Transformers |

| RAG Framework | Custom RAG Pipeline |

| Retrieval | BM25, Semantic Search |

| Vector Database | ChromaDB |

| Embeddings | Sentence Transformers |

| Fine-Tuning Tools | PyTorch, PEFT, LoRA / QLoRA |

| Backend | FastAPI |

| Frontend | Streamlit |

| API Server | Uvicorn |

| Prompt Engineering | Few-Shot Prompting |

| Version Control | Git, GitHub |



\## System Architecture



```text

&#x20;            Customer Query

&#x20;                   |

&#x20;                   v

&#x20;            Streamlit UI

&#x20;                   |

&#x20;                   v

&#x20;             FastAPI API

&#x20;                   |

&#x20;                   v

&#x20;            RAG Pipeline

&#x20;                   |

&#x20;         +---------+---------+

&#x20;         |                   |

&#x20;         v                   v

&#x20;     BM25 Search       Vector Search

&#x20;         |                   |

&#x20;         |                ChromaDB

&#x20;         |                   |

&#x20;         +---------+---------+

&#x20;                   |

&#x20;                   v

&#x20;          Relevant Documents

&#x20;                   |

&#x20;                   v

&#x20;         Prompt Engineering

&#x20;                   |

&#x20;                   v

&#x20;             LLM Generation

&#x20;                   |

&#x20;                   v

&#x20;         Customer Support Answer

```



\## Knowledge Base



The system uses six enterprise policy documents:



1\. `account\_policy.md`

2\. `delivery\_policy.md`

3\. `payment\_policy.md`

4\. `refund\_policy.md`

5\. `returns\_policy.md`

6\. `subscription\_policy.md`



These documents provide the knowledge required to answer customer support questions.



\## Project Structure



```text

Enterprise-Customer-Support-Intelligence-System/

│

├── data/

│   ├── raw/

│   │   └── tickets.jsonl

│   │

│   ├── knowledge\_base/

│   │   ├── account\_policy.md

│   │   ├── delivery\_policy.md

│   │   ├── payment\_policy.md

│   │   ├── refund\_policy.md

│   │   ├── returns\_policy.md

│   │   └── subscription\_policy.md

│   │

│   └── evaluation/

│       └── queries.jsonl

│

├── src/

│   ├── api/

│   │   ├── \_\_init\_\_.py

│   │   └── server.py

│   │

│   ├── rag/

│   │   ├── pipeline.py

│   │   ├── retrieval.py

│   │   ├── vector\_store.py

│   │   └── document\_loader.py

│   │

│   ├── prompts/

│   │   └── templates.py

│   │

│   ├── data/

│   │   └── prepare\_dataset.py

│   │

│   └── main.py

│

├── frontend/

│   └── app.py

│

├── artifacts/

├── tests/

├── requirements.txt

├── .gitignore

└── README.md

```



\*Note: This is the logical project structure; adjust the tree to match the actual files in your repository.\*



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/Sharmila-nagamalla/Enterprise-Customer-Support-Intelligence-System.git

```



\### 2. Navigate to the project



```bash

cd Enterprise-Customer-Support-Intelligence-System

```



\### 3. Create a virtual environment



```bash

python -m venv .venv

```



\### 4. Activate the environment



Windows CMD:



```cmd

.venv\\Scripts\\activate

```



\### 5. Install dependencies



```bash

pip install -r requirements.txt

```



\### 6. Configure environment variables



Create a `.env` file in the project root and configure the required model credentials and application settings.



Never commit API keys or secrets to GitHub.



\## Running the Application



\### 1. Run the FastAPI Backend



```bash

uvicorn src.api.server:app --host 127.0.0.1 --port 8000 --reload

```



FastAPI URL:



http://127.0.0.1:8000



API documentation:



http://127.0.0.1:8000/docs



\### 2. Run the Streamlit Frontend



Open a second terminal:



```bash

streamlit run frontend/app.py

```



Streamlit URL:



http://localhost:8501



\### 3. Run the Command-Line Application



```bash

python -m src.main --question "My payment was deducted but my order is not confirmed"

```



Enable few-shot prompting:



```bash

python -m src.main --question "My payment was deducted but my order is not confirmed" --few-shot

```



\## API Testing



Endpoint:



`POST /ask`



Example request:



```json

{

&#x20;   "question": "My payment was deducted but my order is not confirmed",

&#x20;   "few\_shot": true

}

```



The API processes the customer query through the RAG pipeline and returns the generated response.



\## Future Enhancements



\- Advanced LLM fine-tuning using LoRA and QLoRA.

\- Improved retrieval using reranking models.

\- RAG evaluation using RAGAS.

\- Conversation memory and multi-turn dialogue.

\- Agentic AI workflows using LangGraph.

\- Customer sentiment analysis.

\- Production deployment using Docker and AWS.

\- Authentication and role-based access control.



\## Learning Outcomes



Through this project, the following concepts are explored:



\- Retrieval-Augmented Generation architecture.

\- Semantic and keyword-based information retrieval.

\- Vector embeddings and similarity search.

\- LLM integration and prompt engineering.

\- REST API development using FastAPI.

\- Interactive application development using Streamlit.

\- Enterprise knowledge-base processing.



\## Author



\*\*N. Sharmila\*\*



AI/ML and Generative AI Enthusiast



GitHub: https://github.com/Sharmila-nagamalla



\---



⭐ If you find this project interesting, feel free to explore the repository and provide feedback.

