# Document Q&A RAG Application

Hey there! This is a Document Q&A web application I built. It lets you upload a text file and ask questions about it, and the app will generate answers based *strictly* on what's inside the document. It uses a technique called Retrieval-Augmented Generation (RAG).

## Tech Stack
- **Backend:** Python, FastAPI, LangChain
- **Frontend:** Vanilla HTML, CSS, JavaScript (No React/Vue overhead!)
- **AI/ML:** Llama 3.1 via Groq API (for really fast text generation), Sentence Transformers (`all-MiniLM-L6-v2`) for local document embeddings.

## How it works
1. **Upload:** You upload a `.txt` file via the frontend. 
2. **Chunking & Storage:** The FastAPI backend splits the file into small chunks, turns them into embeddings (vectors), and stores them in memory.
3. **Question & Answer:** When you ask a question, the backend searches for the closest matching text chunks and passes them to Llama 3.1 to generate an exact answer! It won't try to guess or use general knowledge.

## Setup Instructions

### 1. Set up the Backend
First, open up a terminal and go into the `backend` folder. I highly recommend using a virtual environment:

```sh
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

You'll need a Groq API Key to run the language model. Create a `.env` file in the `backend` folder and add your key

To run the backend server:
```sh
uvicorn main:app --reload
```
It will start running on `http://localhost:8000`.

### 2. Run the Frontend
The frontend is super simple. Open a new terminal window, go to the `frontend` folder, and spin up a quick Python server:
```sh
cd frontend
python -m http.server 8080
```
Then navigate to `http://localhost:8080` in your web browser. 

Done! You can now upload a text file and start asking questions.
