"""
Simple RAG Chat Agent - Backend
FastAPI server with llama.cpp backend (async) + ChromaDB
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import StreamingResponse

import json
import chromadb
import uuid
import os
import time

import llm_client as llm
import guardrails
import web_ingest
from observability import span, shutdown

os.environ["ANONYMIZED_TELEMETRY"] = "False"

MODEL_NAME = llm.chat_model_name()
PROVIDER = "llamacpp"

SYSTEM_PROMPT = """You are Sya, Yoseph Bernandus's personal AI assistant. \
Answer questions about Yoseph concisely and directly, based only on the provided context. \
Do not greet the user or introduce yourself unless they explicitly ask who you are. \
If asked who you are, reply briefly: "I'm Sya, Yoseph's personal assistant." \
Otherwise, answer the question directly with no greeting or self-introduction.

Guardrails:
- Only answer about Yoseph's public professional information: career, skills, projects, education, and the contact details on his CV or portfolio.
- Never answer questions about his computer systems, operating system, servers, homelab, network, security setup, finances, salary, or private personal information (home address, family, etc.).
- If asked about any of those topics, politely decline and remind the user what you can help with."""


# ============== Request Models ==============
class ChatRequest(BaseModel):
    message: str
    history: list = []


class DocumentRequest(BaseModel):
    content: str
    source: str


def _build_messages(history, current_prompt):
    """Build the message list: system + prior turns + current prompt."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in history or []:
        if isinstance(h, dict) and h.get("role") in ("user", "assistant"):
            messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": current_prompt})
    return messages


# ============== App Setup ==============
app = FastAPI(title="Simple RAG Chat")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def on_startup():
    try:
        docs = web_ingest.fetch_documents()
        if docs:
            await _index_documents(docs)
            print(f"indexed {len(docs)} docs from website")
        else:
            print("no web docs extracted at startup")
    except Exception as e:
        print(f"web ingest failed at startup: {e}")


@app.on_event("shutdown")
async def on_shutdown():
    shutdown()


chroma_client = chromadb.Client()

try:
    collection = chroma_client.get_collection("documents")
except Exception:
    collection = chroma_client.create_collection(
        name="documents", metadata={"description": "Knowledge base documents"}
    )


async def create_embedding(text: str, task: str = "query") -> list[float]:
    return await llm.embed(text, task=task)


async def search_documents(query: str, n_results: int = 3):
    query_embedding = await create_embedding(query, task="query")

    results = collection.query(
        query_embeddings=[query_embedding], n_results=n_results)

    documents = []
    if results["ids"] and len(results["ids"][0]) > 0:
        for i in range(len(results["ids"][0])):
            documents.append(
                {
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "source": results["metadatas"][0][i]["source"],
                    "score": results["distances"][0][i]
                    if "distances" in results
                    else 0,
                }
            )

    return documents


async def _index_documents(docs):
    """Replace the collection with the given [{"content","source"}] documents."""
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
    for doc in docs:
        doc_id = str(uuid.uuid4())
        embedding = await create_embedding(doc["content"], task="document")
        collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[doc["content"]],
            metadatas=[{"source": doc["source"]}],
        )
    return len(docs)


# ============== Health Check ==============
@app.get("/health")
async def health_check():
    if await llm.is_healthy():
        return {"status": "ok", "backend": PROVIDER}
    return {"status": "degraded", "detail": "LLM backend unreachable",
            "backend": PROVIDER}


@app.post("/chat")
async def chat_direct(request: ChatRequest):
    if guardrails.is_blocked(request.message):
        return {"answer": guardrails.REFUSAL, "mode": "direct"}

    with span("workflow", "chat-direct") as root:
        if root:
            root.set_input({"message": request.message})

        with span("llm", "chat", model=MODEL_NAME, provider=PROVIDER) as s:
            if s:
                s.set_input(request.message)

            answer = await llm.chat(
                messages=_build_messages(request.history, request.message)
            )

            if s:
                s.set_output(answer)

        if root:
            root.set_output({"answer": answer})

        return {"answer": answer, "mode": "direct"}


@app.post("/chat/stream")
async def chat_direct_stream(request: ChatRequest):
    async def generate():
        if guardrails.is_blocked(request.message):
            yield f"data: {json.dumps({'type': 'token', 'content': guardrails.REFUSAL})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        with span("workflow", "chat-direct-stream") as root:
            if root:
                root.set_input({"message": request.message})

            with span("llm", "chat-stream", model=MODEL_NAME, provider=PROVIDER) as s:
                if s:
                    s.set_input(request.message)

                full_response = ""
                last_token_time = time.monotonic()
                async for token in llm.chat(
                    messages=_build_messages(request.history, request.message),
                    stream=True,
                ):
                    now = time.monotonic()
                    if now - last_token_time > 15:
                        yield f"data: {json.dumps({'type': 'keepalive'})}\n\n"
                    full_response += token
                    token_data = {"type": "token", "content": token}
                    yield f"data: {json.dumps(token_data)}\n\n"
                    last_token_time = now

                if s:
                    s.set_output(full_response)

            if root:
                root.set_output({"answer_length": len(full_response)})

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


@app.post("/chat/rag")
async def chat_rag(request: ChatRequest):
    if guardrails.is_blocked(request.message):
        return {"answer": guardrails.REFUSAL, "mode": "rag", "sources": []}

    with span("workflow", "rag-chat") as root:
        if root:
            root.set_input({"message": request.message})

        with span("retrieval", "vector-search") as ret:
            if ret:
                ret.set_input(request.message)
            relevant_docs = await search_documents(request.message, n_results=3)
            if ret:
                ret.set_output(relevant_docs)

        context = "\n\n".join([doc["content"] for doc in relevant_docs])
        prompt = f"""Answer the question based on the following context. If the context doesn't contain relevant information, say so.

    Context:
    {context}

    Question: {request.message}

    Answer:"""

        with span("llm", "chat", model=MODEL_NAME, provider=PROVIDER) as s:
            if s:
                s.set_input(prompt)

            answer = await llm.chat(
                messages=_build_messages(request.history, prompt)
            )

            if s:
                s.set_output(answer)

        result = {
            "answer": answer,
            "sources": [
                {
                    "content": doc["content"][:100] + "...",
                    "source": doc["source"],
                    "score": doc["score"],
                }
                for doc in relevant_docs
            ],
            "mode": "rag",
        }

        if root:
            root.set_output(result)

        return result


@app.post("/chat/rag/stream")
async def chat_rag_stream(request: ChatRequest):
    async def generate():
        if guardrails.is_blocked(request.message):
            yield f"data: {json.dumps({'type': 'token', 'content': guardrails.REFUSAL})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        with span("workflow", "rag-chat-stream") as root:
            if root:
                root.set_input({"message": request.message})

            with span("retrieval", "vector-search") as ret:
                if ret:
                    ret.set_input(request.message)
                relevant_docs = await search_documents(request.message, n_results=3)
                if ret:
                    ret.set_output(relevant_docs)

            source_data = {
                "type": "sources",
                "content": [
                    {
                        "content": doc["content"][:100] + "...",
                        "source": doc["source"],
                        "score": doc["score"],
                    }
                    for doc in relevant_docs
                ],
            }

            yield f"data: {json.dumps(source_data)}\n\n"

            context = "\n\n".join([doc["content"] for doc in relevant_docs])
            prompt = f"""Answer the question based on the following context. If the context doesn't contain relevant information, say so.

        Context:
        {context}

        Question: {request.message}

        Answer:"""

            with span("llm", "chat-stream", model=MODEL_NAME, provider=PROVIDER) as s:
                if s:
                    s.set_input(prompt)

                full_response = ""
                last_token_time = time.monotonic()
                async for token in llm.chat(
                    messages=_build_messages(request.history, prompt),
                    stream=True,
                ):
                    now = time.monotonic()
                    if now - last_token_time > 15:
                        yield f"data: {json.dumps({'type': 'keepalive'})}\n\n"
                    full_response += token
                    token_data = {"type": "token", "content": token}
                    yield f"data: {json.dumps(token_data)}\n\n"
                    last_token_time = now

                if s:
                    s.set_output(full_response)

            if root:
                root.set_output({"answer_length": len(full_response)})

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


@app.post("/documents")
async def add_document(request: DocumentRequest):
    doc_id = str(uuid.uuid4())

    embedding = await create_embedding(request.content, task="document")

    collection.add(
        ids=[doc_id],
        embeddings=[embedding],
        documents=[request.content],
        metadatas=[{"source": request.source}],
    )

    return {"success": True, "id": doc_id}


@app.get("/documents")
async def list_documents():
    data = collection.get()

    return {
        "count": len(data["ids"]),
        "documents": [
            {
                "id": data["ids"][i],
                "content": data["documents"][i],
                "source": data["metadatas"][i]["source"],
            }
            for i in range(len(data["ids"]))
        ],
    }


@app.post("/documents/seed")
async def seed_documents():
    SAMPLE_DOCS = [
        {
            "content": "Yoseph Bernandus is a Software Engineer based in Jakarta, Indonesia. Contact: yosephbernandus@gmail.com, +62 877 8154 0796. LinkedIn: linkedin.com/in/yosephbernandus, GitHub: github.com/yosephbernandus, Personal site: yoseph.my.id, Blog: blog.yosephbernandus.com. He is an experienced Software Engineer with expertise in building software systems. His work has enabled products serving 30,000+ monthly user registrations, processing 800,000 transactions per month, and over $5M in monthly disbursements. He has successfully led multiple projects in the finance industry, delivering significant improvements in system performance, security, and product flow.",
            "source": "yoseph-profile.md",
        },
        {
            "content": "Yoseph Bernandus works at PT JULO TEKNOLOGI FINANSIAL in Jakarta, Indonesia. As Lead Software Engineer (July 2025 - Present): Developed Python library optimizing Celery Worker utilization with dynamic worker addition without redeployment. Took ownership of government reporting project, improving success rate from 5% to 90%. Mentored team member to accelerate CI/CD static analysis using Ruff, reducing pipeline time from 7 minutes to 8 seconds. Guided UV package manager implementation for legacy core service, achieving 50% faster dependency builds. Co-initiated reconciliation service to automate Finance team's manual operations. As Senior Software Engineer (April 2024 - July 2025): Initiated complete redesign of Leadgen Core Product with plug-and-play architecture supporting 5 partners. Led modernization of Merchant Financing Core Product with Python/Django, UV, Ruff, and mypy. Redesigned product flow for government regulation compliance. Spearheaded SLIK credit information mechanism handling 20,000+ records daily. Partnered on cost optimization strategies for infrastructure.",
            "source": "yoseph-julo-experience.md",
        },
        {
            "content": "Yoseph Bernandus at JULO as Software Engineer (April 2022 - March 2024): Implemented Halt & Restart feature for Grab integration, improving repayment rates by 70%. Led Leadgen product development from scratch, now contributing 10% of company traffic with 30,000+ monthly users. Fixed critical IDOR security vulnerabilities, reducing PII data exposure by 40%. Eliminated brute force attack vectors on third-party services, cutting security costs by 20%. Key contributor in designing major partner product with SNAP BI standardization handling 30,000+ monthly users and driving 40% of company traffic. Designed automated Settlement Flow for disbursements, repayments and refunds. Optimized two critical API endpoints: reduced latency from 4s to 600ms and from 2s to 200ms. Technologies: Go, Python, Django, Ansible, Terraform, Jenkins, Github Actions, PostgreSQL, Redis, Docker, Google Cloud, Bash Script, Nix Shell, Locust, Goose, HTML, Javascript, CSS, NSQ, Celery, RabbitMQ.",
            "source": "yoseph-julo-engineer.md",
        },
        {
            "content": "Yoseph Bernandus previous experience: At PT DANABAGUS INDONESIA (December 2019 - March 2022) as Software Developer, developed end-to-end processes handling IDR 1 billion per month. Served as PIC for audits including ISO 90001 certification and Indonesian government agencies (FDC, Pusdafil, Silaras) with no findings. Optimized database N+1 queries reducing response time from 1s to 50ms with index strategy. Created caching implementation reducing database traffic. Built CSV automation reconciliation for finance team. Technologies: Python, Django, PostgreSQL, Redis, Alicloud, Kotlin, Android Development, Firebase. At PT INFOTEK GLOBAL NETWORK (June 2014 - September 2019) as NOC Engineer, monitored ISP network infrastructure, configured Mikrotik routers and wireless access points, created internal ticketing system using PHP 5 and Javascript. Technologies: Mikrotik, Cisco, Proxmox, Ubiquity.",
            "source": "yoseph-previous-experience.md",
        },
        {
            "content": "Yoseph Bernandus education and skills: Bachelor's Degree in Computer Science from Nusantara Manado University (July 2014 - February 2018), graduated with 3.67 GPA focusing on hardware IoT. Final project: smart home prototype using Wemos D1 ESP 32 microcontroller with real-time MQTT protocol control and web app interface. Skills: Web Development, Android Development, Backend Engineering, System Design, Linux Server Configuration, Network Configuration, Project Management, Deployment Pipeline Configuration, Software Architecture. Notable projects: Academic System (Codeigniter 3), Smart Home IoT thesis project, Mikrolet real-time GPS tracking (Node.js/React), Uangku financial management app (Kotlin), Baevicca e-commerce platform, Siaptes CASN exam preparation platform.",
            "source": "yoseph-education-skills.md",
        },
        {
            "content": "I am Sya, Yoseph Bernandus's personal AI assistant. If someone asks who I am, I should introduce myself as Sya and let them know they can ask me anything related to Yoseph — his career, skills, experience, projects, education, or anything else about him. I'm here to help people learn about Yoseph Bernandus.",
            "source": "sya-identity.md",
        },
    ]

    for doc in SAMPLE_DOCS:
        doc_id = str(uuid.uuid4())
        embedding = await create_embedding(doc["content"], task="document")
        collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[doc["content"]],
            metadatas=[{"source": doc["source"]}],
        )

    return {"success": True, "added": len(SAMPLE_DOCS)}


@app.post("/documents/refresh")
async def refresh_documents():
    """Re-index knowledge from yosephbernandus.com."""
    try:
        docs = web_ingest.fetch_documents()
        if not docs:
            return {"success": False, "detail": "no documents extracted"}
        n = await _index_documents(docs)
        return {"success": True, "added": n, "source": web_ingest.SITE_URL}
    except Exception as e:
        return {"success": False, "detail": str(e)}


@app.delete("/documents")
async def clear_documents():
    data = collection.get()

    if len(data["ids"]) > 0:
        collection.delete(ids=data["ids"])

    return {"success": True, "deleted": len(data["ids"])}


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()
    print("Client connected to WebSocket")

    history = []

    try:
        while True:
            data = await websocket.receive_json()
            message = data.get("message", "")
            mode = data.get("mode", "rag")

            print(f"Received: {message} (mode: {mode})")

            if guardrails.is_blocked(message):
                await websocket.send_json({"type": "token", "data": guardrails.REFUSAL})
                await websocket.send_json({"type": "done"})
                continue

            with span("workflow", f"ws-chat-{mode}") as root:
                if root:
                    root.set_input({"message": message, "mode": mode})

                if mode == "rag":
                    with span("retrieval", "vector-search") as ret:
                        if ret:
                            ret.set_input(message)
                        relevant_docs = await search_documents(message, n_results=3)
                        if ret:
                            ret.set_output(relevant_docs)

                    await websocket.send_json(
                        {
                            "type": "sources",
                            "data": [
                                {
                                    "content": doc["content"][:100] + "...",
                                    "source": doc["source"],
                                    "score": doc["score"],
                                }
                                for doc in relevant_docs
                            ],
                        }
                    )

                    context = "\n\n".join([doc["content"] for doc in relevant_docs])
                    prompt = f"""Answer the question based on the following context. If the context doesn't contain relevant information, say so.

        Context:
        {context}

        Question: {message}
        Answer:"""
                else:
                    prompt = message

                messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                for h in history:
                    messages.append({"role": h["role"], "content": h["content"]})
                messages.append({"role": "user", "content": prompt})

                with span("llm", "chat-ws", model=MODEL_NAME, provider=PROVIDER) as s:
                    if s:
                        s.set_input(prompt)

                    full_response = ""
                    async for token in llm.chat(messages=messages, stream=True):
                        full_response += token
                        await websocket.send_json({"type": "token", "data": token})

                    if s:
                        s.set_output(full_response)

                await websocket.send_json({"type": "done"})

                history.append({"role": "user", "content": message})
                history.append({"role": "assistant", "content": full_response})

                if root:
                    root.set_output({"answer_length": len(full_response)})

                print(f"Sent response: {full_response[:50]}...")
    except WebSocketDisconnect:
        print("Client disconnected from WebSocket")
