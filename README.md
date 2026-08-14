# 🏢 Agam 2.0 — AI-Powered Multi-Modal Real Estate Search & Verification Engine

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110.0-009688.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-EE4C2C.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1%20FP16-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E.svg)](https://huggingface.co/docs/transformers/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-00599C.svg)](https://github.com/facebookresearch/faiss)

---

## 📌 Executive Overview

**Agam 2.0** is an enterprise-grade real estate search and automated due-diligence platform powered by deep learning, multi-modal vector search, and computer vision. 

Traditional real estate platforms rely on rigid keyword matching, which fails on nuanced architectural queries like *"modern open-plan kitchen with an island and hardwood floors"*, resulting in low precision and false positives. Furthermore, unverified seller uploads lead to inaccurate listing claims.

Agam 2.0 solves this by implementing a **4-stage multi-modal search engine** (combining OpenAI CLIP vector retrieval, Groq LLM query decomposition, and HuggingFace BLIP-ITM GPU cross-attention candidate reranking) alongside an **automated computer vision due-diligence agent** (YOLOv8 object detection, OpenCV visual quality scoring, and LangGraph verification workflows).

---

## ✨ Key Platform Features

### 🔍 1. Multi-Modal Compositional Search Engine
- **LLM Query Decomposition:** Uses Llama 3 (via Groq) to decompose complex natural language prompts into structured sub-query signals (`Room`, `Style`, `Feature`, `Material`).
- **Vector Retrieval:** OpenAI CLIP (`ViT-B/32`) generates high-dimensional image and text embeddings indexed in **FAISS** for fast top-K candidate candidate retrieval.
- **Deep Visual Reranking:** HuggingFace BLIP-ITM (`Salesforce/blip-itm-base-coco`) performs fine-grained vision-text cross-attention reranking directly on GPU (CUDA FP16).
- **Empirical Signal Calibration:** Calibrates sub-query scores across empirical bounds ($P_{01} - P_{99}$) with geometric mean variance penalty to prevent ceiling saturation or floor clamping.

### 🛡️ 2. Automated AI Due-Diligence & Listing Verification
- **YOLOv8 Object Detection:** Detects structural furniture (sofas, tables, laptops, beds, appliances) with a strict $\ge 0.50$ confidence threshold filter to eliminate false positives.
- **CLIP Zero-Shot Room Classification:** Automatically categorizes property photos into standard room types (`living room`, `kitchen`, `bedroom`, `bathroom`, `study room`, `balcony`).
- **OpenCV Visual Quality Scoring:** Assesses image resolution, blurriness, brightness, and contrast to compute a overall listing verification score ($0 - 10$).
- **BLIP Automated Captioning:** Generates natural language descriptions and verified feature tags for property galleries.
- **LangGraph Verification Agent:** Automatically compares seller text claims against AI vision detections and flags discrepancies for administrative review.

### 💻 3. Interactive Dashboards & User Experience
- **Buyer Discovery Portal:** Real-time semantic search with interactive filters, image verification badges, and detail drawers.
- **Seller Management & Upload Studio:** Instant drag-and-drop property image analysis with real-time AI due-diligence feedback.
- **Admin Moderation & Analytics Panel:** Flagged listing review workflows, platform usage analytics, and agent audit logs.

---

## 🏗️ System Architecture & Workflow

```mermaid
graph TD
    UserQuery["User Natural Language Query<br/>('modern kitchen with island')"] --> LLM["Groq LLM Query Decomposer<br/>(Llama 3)"]
    LLM --> SubQueries["Sub-Queries:<br/>• Room: kitchen<br/>• Style: modern<br/>• Feature: island"]
    
    SubQueries --> CLIP["CLIP Candidate Retrieval<br/>(FAISS Top-K Candidates)"]
    CLIP --> CandidatePool["Candidate Image Pool"]
    
    CandidatePool --> BLIP["BLIP-ITM GPU Reranker<br/>(CUDA FP16 Cross-Attention)"]
    BLIP --> RawScores["Raw Sub-Scores"]
    
    RawScores --> Calibrator["Empirical Calibration Engine<br/>(Min-Max P01-P99 Bounds)"]
    Calibrator --> Aggregator["Geometric Mean Aggregator<br/>+ Variance Penalty"]
    
    Aggregator --> FinalRank["Final Ranked Search Results"]
```

---

## 🛠️ Technology Stack

| Layer | Technology / Library | Description |
| :--- | :--- | :--- |
| **Framework & API** | FastAPI, Python 3.11, Uvicorn | High-performance asynchronous REST API backend |
| **Deep Learning & GPU** | PyTorch 2.5.1+cu121, CUDA 12.1 | GPU-accelerated FP16 half-precision inference |
| **Multi-Modal Vision** | HuggingFace Transformers, OpenAI CLIP | BLIP-ITM (`Salesforce/blip-itm-base-coco`) & CLIP `ViT-B/32` |
| **Object Detection** | Ultralytics YOLOv8 (`yolov8n.pt`) | Real-time object and furniture feature detection |
| **Computer Vision** | OpenCV (`opencv-python`), PIL | Image quality assessment, blur detection, resolution scoring |
| **Vector Database** | Facebook AI Similarity Search (FAISS) | Fast vector indexing and nearest-neighbor search |
| **Agentic AI** | LangChain, LangGraph, Groq API | Graph-based due-diligence verification and LLM decomposition |
| **Database & ORM** | SQLAlchemy, SQLite / PostgreSQL, Alembic | Relational database mapping and schema migrations |
| **Frontend UI** | HTML5, Vanilla CSS / Tailwind CSS, JavaScript ES6+ | Responsive multi-role Web App with dynamic UI components |

---

## 📂 Repository Directory Structure

```text
Agam-2.0/
├── README.md                                  # Comprehensive Platform Documentation
├── SEARCH_ENHANCEMENTS.md                     # Multi-Modal Search Architecture Specification
├── CHANGELOG.md                               # Release & System Evolution Log
├── AGAM_2.0_PHASES_0_TO_7_COMPREHENSIVE_REPORT.md  # System Audit & Architecture Report
│
├── backend/
│   ├── app/
│   │   ├── main.py                            # FastAPI Entry Point & Startup Model Warmup
│   │   ├── config.py                          # Global Platform & Security Configuration
│   │   ├── database.py                        # SQLAlchemy Database Engine Setup
│   │   ├── db_sync.py                         # Automatic Schema Sync & Migration Tool
│   │   ├── dependencies.py                    # FastAPI Auth & DB Dependency Injection
│   │   │
│   │   ├── agents/                            # AI Agentic Pipelines & Workflows
│   │   │   ├── search/                        # LLM Query Decomposition (query_decomposer.py)
│   │   │   ├── verification/                  # LangGraph Verification Graph & Defect Scanner
│   │   │   ├── concierge/                     # Buyer Concierge Conversational Agent
│   │   │   ├── due_diligence/                 # Legal & Document Audit Sub-Agents
│   │   │   └── coach/                         # Seller Quality Optimization Coach
│   │   │
│   │   ├── models/                            # SQLAlchemy Relational Database Schemas
│   │   │   ├── user.py                        # User Roles (Buyer, Seller, Admin)
│   │   │   ├── property.py                    # Property Listings & Feature Schemas
│   │   │   ├── property_image.py              # Photo Gallery & Room Types
│   │   │   ├── document.py                    # Due-Diligence Legal Documents
│   │   │   ├── message.py                     # Platform Messaging Data
│   │   │   └── verification_flag.py          # AI Verification & Defect Flag Records
│   │   │
│   │   ├── routes/                            # FastAPI REST API Controllers
│   │   │   ├── search_routes.py               # Enhanced Multi-Modal Search Endpoints
│   │   │   ├── upload_routes.py               # Property Image Upload & AI Tagging
│   │   │   ├── property_routes.py             # Listing Creation & Management
│   │   │   ├── auth_routes.py                 # JWT Authentication & Profile Routes
│   │   │   ├── admin_routes.py                # Moderation & Analytics Endpoints
│   │   │   ├── document_routes.py             # Due-Diligence Document Auditing
│   │   │   ├── chat_routes.py                 # Concierge AI Chat Services
│   │   │   └── message_routes.py              # Buyer-Seller Direct Messaging
│   │   │
│   │   ├── search/                            # Core Search & Ranking Engine
│   │   │   └── aggregation.py                 # Empirical Score Calibration & Geometric Mean Aggregator
│   │   │
│   │   ├── services/                          # Machine Learning & AI Inference Services
│   │   │   ├── blip_service.py                # BLIP ITM Cross-Attention Reranker & Captioning (GPU)
│   │   │   ├── clip_service.py                # OpenAI CLIP Vector Embeddings Generator
│   │   │   ├── enhanced_search_service.py     # Multi-Modal Compositional Search Pipeline
│   │   │   ├── object_detection.py            # YOLOv8 Real-Time Furniture & Object Detection
│   │   │   ├── room_classifier.py             # CLIP Zero-Shot Room Type Classifier
│   │   │   ├── groq_service.py                # Llama 3 LLM Query Decomposition Service
│   │   │   ├── document_agent.py              # Document Analysis & Legal OCR Extraction
│   │   │   ├── automation_pipeline.py         # Automated End-to-End Due-Diligence Pipeline
│   │   │   ├── quality_service.py             # OpenCV Image Resolution & Blur Assessor
│   │   │   └── auth_service.py                # Password Hashing & JWT Security Tokens
│   │   │
│   │   ├── vector_store/                      # FAISS Vector Indexing & Nearest Neighbor Search
│   │   │   └── faiss_index.py                 # FAISS Index Storage & Vector Query Engine
│   │   │
│   │   └── eval/                              # Benchmark Evaluation Suite
│   │       ├── search_eval_set.py             # 36 Ground-Truth Evaluation Queries
│   │       └── run_eval.py                    # Benchmark Execution & Metric Reporter
│   │
│   ├── alembic/                               # Alembic Database Migration Scripts
│   ├── alembic.ini                            # Migration Configuration
│   └── requirements.txt                       # Backend Python Dependencies
│
└── frontend/                                  # Web Application User Interface
    ├── index.html                             # Platform Landing & Hero Page
    ├── buyer.html                             # Buyer Discovery & Semantic Search Portal
    ├── property.html                          # Property Details & AI Due-Diligence Drawer
    ├── seller-upload.html                     # Seller Property Upload & Instant Verification Studio
    ├── seller-dashboard.html                  # Seller Listing Portfolio Dashboard
    ├── seller-analysis.html                   # Seller AI Listing Optimization Insights
    ├── admin-dashboard.html                   # Admin Platform Moderation Dashboard
    ├── admin-analytics.html                   # Admin Real-Time Platform Analytics
    ├── admin-moderation.html                  # Admin Flagged Listing Review Portal
    ├── admin-users.html                       # Admin User Management Interface
    ├── ai-insights.html                       # Due-Diligence AI Analysis Viewer
    ├── 3d-view.html                           # Property 3D Virtual Tour Viewer
    ├── messages.html                          # Platform Messaging Portal
    ├── login.html                             # User Authentication & Sign-in Interface
    └── js/
        └── api.js                             # Unified Frontend REST API Client
```

---

## 🚀 Getting Started

### Prerequisites
- **Python:** `3.11` or higher
- **NVIDIA GPU (Recommended):** RTX 30xx/40xx with CUDA 12.1 drivers (Fallback to CPU supported)
- **Git:** Installed on system

---

