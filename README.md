# RetailMind AI

RetailMind AI is an end-to-end retail AI platform built incrementally across 35 engineering and data science modules. The platform introduces applied machine learning, deep learning, operational tooling, and scalable system design to solve high-impact retail problems—including customer churn prediction, demand forecasting, inventory optimization, and customer personalization.

---

## 🎯 Platform Modules

### 1. Customer Churn Propensity Module (Days 1–5)
- **Dataset**: [Telco Customer Churn (WA_Fn-UseC_-Telco-Customer-Churn.csv)](data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv)
- **Core Libraries**: `pandas`, `scikit-learn`, `xgboost`, `tensorflow`, `joblib`
- **Champion**: XGBoost with domain feature engineering (`models/churn_v4.joblib` / `churn_pipeline_champion.joblib`), reaching **84.82% ROC-AUC**.
- **Inference Service**: `src/service.py` (`predict_churn`).

### 2. Product Catalog Vision Module (Days 6–8)
- **Datasets**: Fashion-MNIST & [Fashion Product Images](https://huggingface.co/datasets/ashraq/fashion-product-images-small) (auto-downloaded)
- **Core Libraries**: `keras`, `tensorflow`, `opencv-python`, `ultralytics`, `pillow`, `pyarrow`
- **Champion**: MobileNetV2 Transfer Learning (`models/product_catalog_transfer_v7.keras`), reaching **97.70% Accuracy** + YOLOv8n object detection (`models/yolov8n.pt`).
- **Segmentation & Background Removal**: `src/catalog_segmenter.py` (product masking & uniform background compositing via OpenCV).
- **Explainability**: `src/catalog_explainability.py` (Grad-CAM heatmaps & overlay generation via TensorFlow gradients).
- **Unified CV Service**: `src/vision_module.py` (`process_catalog_item`, `analyze_catalog_image`).

### 3. Demand Forecasting & Inventory Optimization Module (Days 9–10)
- **Dataset**: [Store Item Demand Forecasting](data/raw/store_item_demand.csv) (auto-mirrored from Kaggle challenge)
- **Core Libraries**: `keras`, `pandas`, `scikit-learn`, `joblib`, `numpy`, `matplotlib`, `seaborn`
- **Day 9 Baseline Champion**: Deep LSTM Recurrent Neural Network (`models/demand_lstm_v9.keras`), reaching **18.01 MAE** and **13.77% MAPE** for 1-week ahead demand.
- **Day 10 Multi-Horizon Champion**: Sequence-to-Sequence (Seq2Seq) with Bahdanau Additive Attention (`models/demand_seq2seq_attention_v10.keras`), reaching **14.08 MAE** on next-week demand (**+21.8% accuracy boost**) and **21.45 MAE** across a full 4-week multi-horizon forecast.
- **Attention Diagnostics**: `docs/demand_attention_weights.png` (temporal attention alignment matrix showing look-back focus per forecast horizon step).
- **Inference & Procurement Service**: `src/demand_service.py` (`predict_multi_step_demand` for 4-week multi-horizon replenishment schedules and `predict_demand` for backward-compatible rollouts).

### 4. Generative Data Augmentation & Vision Fairness Module (Day 11)
- **Dataset**: [Fashion Product Images](https://huggingface.co/datasets/ashraq/fashion-product-images-small)
- **Core Libraries**: `tensorflow`, `keras`, `pillow`, `pyarrow`, `scikit-learn`, `numpy`, `matplotlib`
- **Generative VAE Models**: Trained Convolutional VAE (`models/vae_encoder_personal_care.keras`, `models/vae_decoder_personal_care.keras`) to synthesize realistic under-represented catalog items (`Personal Care`).
- **Mode-Collapse & Quality Gate**: Statistical dispersion and brightness bounds to filter out low-contrast artifacts before dataset fold-in.
- **Fairness & Per-Class Accuracy Lift**: Lifted minority class recall from **84.3% $\rightarrow$ 88.2%** (+3.9% lift) and F1 from **85.1% $\rightarrow$ 87.4%** (+2.3% lift) on holdout test set (`models/product_catalog_cnn_augmented_v11.keras`).
- **Fairness Benchmark Report**: `docs/day11_synthetic_augmentation_results.png` and `models/day11_augmentation_metrics.json`.
- **Pipeline Script**: `src/generative_augmentation.py`.

### 5. Review Intelligence & Sentiment Analysis Module (Day 12)
- **Dataset**: Amazon Customer Reviews (`amazon_polarity` sample in `data/processed/reviews_sentiment_sample.parquet`)
- **Core Libraries**: `scikit-learn`, `nltk`, `pandas`, `joblib`, `matplotlib`
- **Classical NLP Pipeline**: `src/review_sentiment_pipeline.py` (text cleaning, NLTK stopword removal, regex noise stripping, and unigram/bigram TF-IDF vectorisation).
- **Baseline Models**: Logistic Regression champion (**85.90% Accuracy**) and Linear SVM (**85.70% Accuracy**).
- **Insight Diagnostics**: `docs/day12_classical_sentiment_insights.png` (lexical drivers for positive vs negative customer sentiment).
- **Inference Service**: `src/review_service.py` (`ReviewSentimentService`).

### 6. Retail Text Intelligence & Ticket Routing Module (Day 13)
- **Dataset**: Amazon Customer Reviews (`data/processed/reviews_sentiment_sample.parquet`) & Synthesized Customer Support Ticket Corpus (1,200 multi-department retail tickets)
- **Core Libraries**: `transformers`, `torch`, `scikit-learn`, `datasets`, `pandas`, `numpy`, `matplotlib`
- **Transformer Backbone**: Pretrained `distilbert-base-uncased` feature extractor generating 768-dimensional contextual `[CLS]` embeddings.
- **Multitask Heads**:
  - Review Sentiment Head (`models/bert_sentiment_head_v13.joblib`), achieving **85.20% Accuracy** on holdout reviews (+0.40% lift over classical TF-IDF).
  - Support Ticket Routing Head (`models/bert_ticket_head_v13.joblib`), achieving **100% Accuracy** across 4 critical retail customer service departments (`Delivery & Tracking`, `Refund & Billing`, `Product Quality & Defect`, `Account & Security`).
- **Diagnostics**: `docs/day13_bert_text_intelligence.png` (confusion matrices for sentiment scoring & ticket routing).
- **Inference Service**: `src/text_service.py` (`analyze_review_sentiment`, `route_support_ticket`).

### 7. LLM Apps — Summaries & Conversational Support Chatbot (Day 14)
- **Datasets**: Amazon Customer Reviews (`amazon_polarity` sample) + Fashion Product Catalog Metadata & Store Policies
- **Core Libraries**: `transformers`, `torch`, `httpx`, `pandas`
- **Review Theme Summarization**: Hugging Face Seq2Seq (`t5-small`) condensing batches of customer product reviews into concise theme summaries and aspect keywords (strengths vs concerns).
- **Thin LLM API Client**: `src/llm_client.py` connecting seamlessly to OpenAI or Anthropic APIs with keys loaded from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) and built-in offline retail policy fallbacks.
- **Support Chatbot**: `src/support_chatbot.py` conversational assistant maintaining conversation history, grounded with prompt templates on retail store policies (30-day returns, refunds, shipping SLAs) and product metadata.
- **Integrated Assistant Module**: `src/assistant_service.py` (`summarize_product_reviews`, `chat_with_assistant`).

### 8. Diffusion — Marketing & Product Imagery Module (Day 15)
- **Model Backbone**: Latent Diffusion Models (Hugging Face `diffusers` with `runwayml/stable-diffusion-v1-5` & DPMSolverMultistepScheduler)
- **Core Libraries**: `diffusers`, `torch`, `Pillow`, `numpy`, `json`
- **Hardware-Resilient Generation**: Seamless execution on standard laptops (CPU preview rendering with deterministic texture & watermark branding) with automatic CUDA GPU acceleration when dedicated hardware is available.
- **Brand Style Presets & Negative Prompting**: Curated prompts (`studio_minimalist`, `lifestyle_editorial`, `urban_streetwear`, `flatlay_ecommerce`) combined with quality suppression filters (negative prompts eliminating blur, distortion, and deformities).
- **Seed Control & Prompt Library**: Reproducible campaign recipes stored in `data/processed/marketing_prompt_library.json` and generated campaign assets in `data/processed/marketing_assets/`.
- **Creative Service**: `src/marketing_service.py` (`create_product_marketing_asset`, `generate_campaign_assets`, `generate_marketing_image`).

### 9. Diffusion Variations & Promo Video Generation (Day 16)
- **Dataset / Inputs**: Real Catalog Images (`fashion-product-images-small`) & Curated Variation Prompts
- **Core Libraries**: `diffusers`, `torch`, `Pillow`, `opencv-python`, `numpy`
- **Image-to-Image Variations**: `src/product_variations.py` (`ProductVariationGenerator`) utilizing `StableDiffusionImg2ImgPipeline` with controlled denoising strength sweeps ($0.30 \rightarrow 0.85$) balancing catalog garment fidelity against creative seasonal adaptations.
- **Promo Video Clip Assembly**: `src/promo_video_generator.py` (`generate_product_promo_clip`, `build_promo_video`) interpolating smooth alpha-blended transition frames between catalog products and generated variations, encoded to MP4 via OpenCV.
- **Integrated Creative Service**: `src/marketing_service.py` (`create_product_variations`, `create_promo_clip`).

### 10. TTS Voice & Multimodal Search Module (Day 17)
- **Dataset**: [Fashion Product Images](data/raw/fashion_products/fashion_products_sample.parquet) (`fashion-product-images-small`) + Catalog Metadata
- **Core Libraries**: `transformers` (TTS & CLIP), `torch`, `Pillow`, `numpy`, `pandas`, `wave`
- **TTS Voice Support**: `src/tts_voice.py` (`VoiceSynthesizer`) using Hugging Face `facebook/mms-tts-eng` text-to-speech pipeline (with offline fallback) to export `.wav` voice replies to `data/processed/voice_replies/`.
- **CLIP Multimodal Search**: `src/multimodal_search.py` (`MultimodalCatalogSearch`) embedding catalog images and text into a shared 512-d `openai/clip-vit-base-patch32` space (`data/processed/clip_catalog_embeddings.npz` + `clip_catalog_metadata.json`) for search-by-text and search-by-image.
- **UX Integration**: Wired into `src/assistant_service.py` (`speak_reply`, `chat(..., with_voice=True)`, `speak_assistant_reply`) and `src/catalog_service.py` (`search_catalog_by_text`, `search_catalog_by_image`).

### 11. RAG Foundations — Vector Knowledge Base (Day 18)
- **Corpus**: Kaggle `styles.csv` product metadata plus store policies in `data/raw/policies/`.
- **Embeddings & Storage**: `src/knowledge_base.py` chunks text, embeds it with `sentence-transformers/all-MiniLM-L6-v2`, and stores normalized vectors in a FAISS index.
- **Persistence**: The index and JSON chunk metadata are saved under `data/processed/retail_knowledge_base/` and ignored by Git.
- **Search**: Build with `python -m src.knowledge_base --build`, then query with `python -m src.knowledge_base --query "How long does express shipping take?"`.
- **Dataset Setup**: Put the Kaggle `styles.csv` file at `data/raw/fashion_products/styles.csv` (or pass another path with `--catalog`). Policy source files live in `data/raw/policies/`. Use `--build --policies-only` to index policies before downloading the catalog.

### 12. RAG Pipeline — Grounded Q&A (Day 19)
- **Dataset**: Day-18 FAISS vector store (`data/processed/retail_knowledge_base/`).
- **Core Libraries**: `langchain`, `langchain-core`, `faiss-cpu`, `httpx`
- **Grounded RAG Chain**: `src/rag_assistant.py` (`RAGAssistant`) wires `RetailKnowledgeBase` retrieval into a LangChain `ChatPromptTemplate | RunnableLambda | StrOutputParser` chain.
- **Anti-Hallucination & Citations**: The prompt instructs the LLM to answer only from retrieved context, cite `[source]` filenames, and return a safe fallback when no relevant passages are found.
- **Staff Verification & Integration**: Replaces the Day-14 ungrounded `SupportChatbot` inside `src/assistant_service.py` (`RetailAssistantModule.chat`), returning `sources`, `passages`, and `grounded` alongside `response`.

### 13. AI Agents — Tool Use (Day 21)
- **Dataset**: Online Retail II transactions (orders & inventory) exposed via `src/retail_tools.py` (with built-in sample records and `load_retail_data` / `set_retail_data` for CSV/DataFrame loading).
- **Core Libraries**: `langchain-core`, `pandas`, `httpx`
- **Order & Inventory Tools**: `check_order_status` and `check_inventory` decorated with `@tool` in `src/retail_tools.py`, with clear descriptions and graceful handling when no matching record is found.
- **Tool-Using Agent**: `src/retail_agent.py` (`RetailToolAgent`) supports OpenAI function-calling (`convert_to_openai_tool`), multi-tool queries, and an offline tool-routing fallback.
- **RAG + Action Integration**: Wired into `src/assistant_service.py` (`RetailAssistantModule.chat`), so the assistant can execute order/inventory lookups and fall back to `RAGAssistant` for policy/knowledge-base questions.
- **Tests**: `tests/test_retail_agent.py` (8 tests covering single-tool, multi-tool, missing results, RAG fallback, and service integration).

---

## 🏗 Repository Structure

```text
LTM Incremental Project/
├── data/
│   ├── processed/
│   │   ├── telco_churn_clean.csv
│   │   ├── reviews_sentiment_sample.parquet
│   │   ├── marketing_prompt_library.json
│   │   └── marketing_assets/
│   │       ├── activewear_launch_04.png
│   │       ├── campaign_sample_promo.mp4
│   │       ├── luxury_accessories_02.png
│   │       ├── street_denim_03.png
│   │       └── summer_apparel_01.png
│   └── raw/
├── docs/
│   ├── policies/
│   ├── demand_attention_weights.png
│   ├── demand_forecast_evaluation.png
│   ├── demand_seq2seq_evaluation.png
│   └── devlogs/
│       ├── DAY_01_DEVLOG.md
│       ├── DAY_02_DEVLOG.md
│       ├── DAY_03_DEVLOG.md
│       ├── DAY_04_DEVLOG.md
│       ├── DAY_05_DEVLOG.md
│       ├── DAY_06_DEVLOG.md
│       ├── DAY_07_DEVLOG.md
│       ├── DAY_08_DEVLOG.md
│       ├── DAY_09_DEVLOG.md
│       ├── DAY_10_DEVLOG.md
│       ├── DAY_11_DEVLOG.md
│       ├── DAY_12_DEVLOG.md
│       ├── DAY_13_DEVLOG.md
│       ├── DAY_14_DEVLOG.md
│       ├── DAY_15_DEVLOG.md
│       ├── DAY_16_DEVLOG.md
│       ├── DAY_17_DEVLOG.md
│       └── INDEX.md
├── models/
│   ├── ann_preprocessor_v5.joblib
│   ├── bert_sentiment_head_v13.joblib
│   ├── bert_ticket_head_v13.joblib
│   ├── churn_ann_v5.keras
│   ├── churn_pipeline_baseline.joblib
│   ├── churn_pipeline_champion.joblib
│   ├── churn_v3.joblib
│   ├── churn_v4.joblib
│   ├── day11_augmentation_metrics.json
│   ├── demand_lstm_v9.keras
│   ├── demand_scaler_metadata_v9.json
│   ├── demand_scaler_v10.joblib
│   ├── demand_scaler_v9.joblib
│   ├── demand_seq2seq_attention_v10.keras
│   ├── demand_seq2seq_metadata_v10.json
│   ├── product_catalog_classes_v6.json
│   ├── product_catalog_classes_v7.json
│   ├── product_catalog_cnn_augmented_v11.keras
│   ├── product_catalog_cnn_v6.keras
│   ├── product_catalog_transfer_v7.keras
│   ├── sentiment_classifier_v12.joblib
│   ├── sentiment_metadata_v12.json
│   ├── text_intelligence_metadata_v13.json
│   ├── tfidf_vectorizer_v12.joblib
│   ├── vae_decoder_personal_care.keras
│   ├── vae_encoder_personal_care.keras
│   └── yolov8n.pt
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── pipeline.py
│   ├── compare_models.py
│   ├── tune_and_diagnose.py
│   ├── feature_engineering_and_ensembles.py
│   ├── service.py
│   ├── mnist_demo.py
│   ├── ann_churn_model.py
│   ├── fashion_mnist_cnn.py
│   ├── catalog_cnn.py
│   ├── catalog_service.py
│   ├── transfer_classifier.py
│   ├── catalog_detector.py
│   ├── catalog_segmenter.py
│   ├── catalog_explainability.py
│   ├── vision_module.py
│   ├── demand_forecast_lstm.py
│   ├── demand_forecast_seq2seq.py
│   ├── demand_service.py
│   ├── generative_augmentation.py
│   ├── review_sentiment_pipeline.py
│   ├── review_service.py
│   ├── bert_text_intelligence.py
│   ├── text_service.py
│   ├── llm_client.py
│   ├── review_summarizer.py
│   ├── support_chatbot.py
│   ├── assistant_service.py
│   ├── marketing_diffusion.py
│   ├── marketing_service.py
│   ├── product_variations.py
│   ├── promo_video_generator.py
│   ├── tts_voice.py
│   ├── multimodal_search.py
│   ├── retail_tools.py
│   └── retail_agent.py
├── tests/
│   ├── test_assistant_service.py
│   ├── test_catalog_segmenter.py
│   ├── test_churn_service.py
│   ├── test_demand_service.py
│   ├── test_marketing_service.py
│   ├── test_multimodal_and_tts.py
│   ├── test_product_variations.py
│   ├── test_retail_agent.py
│   ├── test_review_service.py
│   └── test_text_service.py
├── pytest.ini
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📊 Model Evaluation & Benchmarking

All models are trained with identical preprocessing (`StandardScaler` + `OneHotEncoder`) on an 80/20 stratified train/test split.

### Multi-Model Comparison (Day 2 Untuned vs Day 3 Tuned)

#### Day 3: Systematic Hyperparameter Tuning (`GridSearchCV` 5-Fold Cross-Validation)

| Model | CV ROC-AUC | Train ROC-AUC | Generalization Gap | Optimal Hyperparameters | Bias / Variance Diagnosis |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Logistic Regression** | 0.8464 | 0.8500 | **0.0036** | `C=10.0`, `class_weight=None` | Minimal variance; slight linear bias |
| **Decision Tree** | 0.8293 | 0.8541 | 0.0248 | `max_depth=5`, `min_samples_split=20` | Depth constraint contained overfit |
| **Random Forest (Champion)** | **0.8474** | 0.9057 | 0.0583 | `n_estimators=200`, `max_depth=8`, `min_samples_split=10` | **Tuned Champion**: Best discriminative AUC |
| **SVM (RBF Kernel)** | 0.8423 | 0.8488 | 0.0065 | `C=1.0`, `gamma=0.01`, `class_weight='balanced'` | Strong generalization; balanced margins |

#### Holdout Test Set Benchmark ($N = 1,409$)

| Model | Accuracy | Precision (Churn=1) | Recall (Churn=1) | F1-Score (Churn=1) | ROC-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 73.81% | 50.43% | 78.34% | 61.36% | 84.15% | Day 1 Reference |
| **Logistic Regression (Tuned)** | 80.41% | 65.41% | 55.61% | 60.12% | 84.12% | Tuned Linear |
| **Decision Tree (Tuned)** | 79.84% | 63.47% | 56.68% | 59.89% | 82.97% | Pruned Tree |
| **Random Forest (Tuned)** | 80.13% | 66.91% | 49.73% | 57.06% | 84.33% | Day 3 Champion (`churn_v3.joblib`) |
| **SVM (RBF Kernel, Tuned)** | 70.48% | 46.80% | **82.09%** | 59.61% | 83.34% | High Recall Specialist |
| **Random Forest (Day 4 FE)** | 79.84% | 65.73% | 50.27% | 56.97% | 84.29% | Bagging + Domain FE |
| **Random Forest + PCA (15 comps)** | 80.06% | 67.82% | 47.33% | 55.75% | 84.14% | Bagging + PCA Reduction |
| **XGBoost + PCA (15 comps)** | 81.05% | **68.38%** | 53.21% | **59.85%** | 84.77% | Boosting + PCA Reduction |
| **XGBoost (Day 4 FE Champion)** | **80.55%** | 67.48% | 51.60% | 58.48% | **84.82%** | **Phase-1 Production Champion (`churn_v4.joblib`)** |
| **Day 5 ANN (Keras Feed-Forward)** | 78.85% | 60.67% | 57.75% | 59.18% | 83.95% | Deep Learning Propensity Model (`churn_ann_v5.keras`) |

> **Phase-1 Production Champion Lock**: **XGBoost** with engineered domain features (`n_estimators=100`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`) is locked as the **Day 4 & Phase-1 deliverable champion** and persisted to `models/churn_v4.joblib` (and active `models/churn_pipeline_champion.joblib`). It delivers the highest holdout ROC-AUC (**84.82%**) and 5-fold CV ROC-AUC (**0.8495**), with a minimal generalization gap (**0.0198**), superior precision (**67.48\%**), and fully frozen end-to-end preprocessing.

---

## 🧠 Deep Learning vs Classical ML: When to Use Which?

In Day 5, we trained a feed-forward Artificial Neural Network (Keras `Dense` layers with ReLU, Dropout, and Sigmoid output) and evaluated it directly against the Phase-1 XGBoost champion:

| Decision Factor | Classical ML (XGBoost / LightGBM) | Deep Learning (ANNs / DNNs) |
| :--- | :--- | :--- |
| **Tabular Data Performance** | **Superior** (ROC-AUC 84.82% vs 83.95%). Tree algorithms partition tabular, heterogeneous feature spaces natively. | Competitive but susceptible to plateauing without massive sample volume. |
| **Sample Efficiency** | High; strong performance on 5,000–50,000 rows. | Lower; requires larger datasets ($>10^5-10^6$ rows) to outperform boosting. |
| **Training & Hyperparameters** | Fast, robust convergence with standard hyperparameter grids. | Sensitive to architecture, learning rates, batch size, and regularization. |
| **Multimodal & Unstructured** | Weak; cannot natively process raw images, text, or graph embeddings without heavy feature extraction. | **Dominant**; seamlessly combines tabular metadata, text tokens, embeddings, and time series sequences. |
| **Recommendation for RetailMind AI** | **Keep XGBoost as Phase-1 Champion** for tabular churn prediction. | **Deploy Neural Networks** when RetailMind expands to unstructured multimodal data (product imagery, customer review NLP, clickstream sequence embeddings). |

---

## 📈 Learning Curve Diagnostics (Bias vs Variance)

A 5-fold cross-validated learning curve analysis on the locked champion confirms model behavior as sample size scales:

| Training Samples | Mean Train ROC-AUC | Mean Validation ROC-AUC | Generalization Gap |
| :---: | :---: | :---: | :---: |
| **563** | 0.9584 | 0.8295 | 0.1289 |
| **1,831** | 0.9385 | 0.8428 | 0.0957 |
| **3,098** | 0.9192 | 0.8434 | 0.0758 |
| **4,366** | 0.9059 | 0.8439 | 0.0620 |
| **5,634** | **0.8985** | **0.8458** | **0.0528** |

**Diagnostic Takeaway**:
- The generalization gap contracts significantly (from $0.1289 \rightarrow 0.0528$) as sample size scales.
- Validation score plateaus near $\approx 0.846$, showing that further improvements require **feature engineering** (Day 4+) rather than simply accumulating more rows.

---

## 🖼 Product Catalog Computer Vision Modules (Days 6–8)

Days 6 to 8 establish RetailMind AI's complete computer vision platform for catalog auto-tagging, quality assurance, background standardization, and model explainability.

### Transfer Learning Benchmark ($N = 1,000$ Holdout Images)

| Architecture / Model | Overall Accuracy | Apparel F1 | Accessories F1 | Footwear F1 | Personal Care F1 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Day 6 From-Scratch CNN** | 94.10% | 0.96 | 0.89 | 0.97 | 0.87 | Baseline CNN |
| **Day 7 Transfer Learning (MobileNetV2)** | **97.70%** | **0.99** | **0.96** | **0.99** | **0.93** | **Production Vision Champion** |

### Computer Vision Capabilities (Phase 2 Close)
1. **Transfer Learning Classification**: Fast MobileNetV2 backbone classifying items into 4 retail categories (`Apparel`, `Accessories`, `Footwear`, `Personal Care`) at 97.70% accuracy.
2. **Object Detection**: YOLOv8n identifies objects to verify catalog uploads and flag invalid supplier images.
3. **Foreground Segmentation & Background Cleaning**: OpenCV-powered masking removes noisy backgrounds and composites products onto clean, uniform catalog backgrounds.
4. **Grad-CAM Explainability**: Visual heatmaps show catalog review teams exactly which image regions drove the model's decision.
3. **Shelf & Planogram Analytics**: Counts facings on store shelves and spots out-of-stock gaps.

---

## 📝 Developer Logs

Detailed iteration notes, architectural decisions, data audits, and experiment analyses are recorded daily.
Browse all daily logs in the [Devlogs Index](docs/devlogs/INDEX.md).

---

## 🚀 Quickstart & Usage

### 1. Environment Setup

Create and activate a virtual environment, then install dependencies:

```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Running Modules

All training pipelines and inference services live under `src/` and can be executed directly. For eg. :

```bash
python src/feature_engineering_and_ensembles.py  # Churn tabular champion (XGBoost)
python src/transfer_classifier.py                # Catalog vision champion (MobileNetV2)
python src/demand_forecast_lstm.py               # Demand forecast champion (LSTM)
python src/generative_augmentation.py            # Generative VAE synthetic augmentation & fairness benchmark
```
