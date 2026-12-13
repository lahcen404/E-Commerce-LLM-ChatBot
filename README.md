# E-Commerce Customer Support LLM

An end-to-end project that fine-tunes a small language model to answer e-commerce customer-support questions. The project covers data preparation, LoRA and QLoRA training, model evaluation, vLLM serving, and a FastAPI/Streamlit chat interface.

**Base model:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Dataset:** [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

## What This Project Includes

- Dataset cleaning, exploration, chat templating, and train/validation/test splitting
- Hugging Face Transformers inference with Qwen 2.5
- Parameter-efficient fine-tuning with LoRA and 4-bit QLoRA
- Automatic and human evaluation
- Base, LoRA, and QLoRA response comparison
- High-throughput inference with vLLM
- FastAPI chat backend and Streamlit chat interface
- Docker environments for notebooks and deployment

## Project Workflow

1. **Explore and clean:** inspect the Bitext customer-support dataset and prepare 26,872 cleaned examples.
2. **Build conversations:** add an e-commerce support system prompt and format messages with the Qwen chat template.
3. **Split data:** create training, validation, and test JSONL files.
4. **Fine-tune:** train LoRA and QLoRA adapters for `Qwen2.5-1.5B-Instruct`.
5. **Evaluate:** compare responses using BLEU, ROUGE, BERTScore, human ratings, and hallucination analysis.
6. **Deploy:** serve the model through vLLM, expose it with FastAPI, and chat through Streamlit.

## Technologies

- **Python 3**, PyTorch, Hugging Face Transformers and Datasets
- **PEFT**, LoRA, QLoRA, `bitsandbytes`, Accelerate, and TRL
- **Evaluate**, ROUGE, and BERTScore
- **FastAPI**, Pydantic, Uvicorn, and Streamlit
- **vLLM**
- **Docker**, Docker Compose, JupyterLab
- **Vast.ai** GPU cloud for training and evaluation

GPU experiments were run on Vast.ai instances, including NVIDIA RTX 4090, RTX 5060 Ti, and RTX PRO 4000 Blackwell hardware.

## Results

| Model | BLEU | ROUGE-1 | BERTScore F1 |
|---|---:|---:|---:|
| Base Qwen | 7.26 | 0.389 | 0.869 |
| LoRA | 27.52 | 0.570 | 0.914 |
| QLoRA | 21.69 | 0.516 | 0.901 |

LoRA produced the strongest automatic metric scores, while QLoRA delivered a strong quality/memory trade-off through 4-bit loading.

The notebooks also generate response comparisons, human-evaluation summaries, hallucination reports, and visual charts.

## Repository Structure

```text
notebooks/       Data exploration, training, evaluation, and vLLM notebooks
src/             Processing, model, training, and evaluation modules
configs/         Base, LoRA, QLoRA, and training settings
data/            Processed datasets and train/validation/test splits
outputs/         LoRA and QLoRA adapters and checkpoints
results/         Model comparisons and evaluation metrics
deployment/      FastAPI API, Streamlit UI, and vLLM launcher
docker/          Jupyter and API container definitions
tests/           Data and model tests
docs/            Additional project documentation
```

## Quick Start

### 1. Create an environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA-enabled environment is recommended for fine-tuning.

The training notebooks were also prepared and run on Vast.ai GPU instances. Install the recorded Vast.ai environment with `pip install -r requirements-vast.txt`, or recreate an equivalent CUDA/PyTorch environment.

### 2. Run with JupyterLab

```bash
cp .env.example .env
# Set JUPYTER_TOKEN and optionally HF_TOKEN in .env
docker compose up --build jupyter
```

Open `http://localhost:8888`. Run the notebooks in numeric order, from `01_dataset_exploration.ipynb` through `08_vllm_deployment.ipynb`.

### 3. Run the chat application

First, start a vLLM OpenAI-compatible server and expose the model as `qlora-ecommerce`. The notebook `08_vllm_deployment.ipynb` contains the setup and adapter/model loading checks.

Then start the FastAPI backend on the host (it connects to vLLM at `http://localhost:8000/v1`):

```bash
cd deployment/api
pip install fastapi uvicorn pydantic httpx
uvicorn main:app --host 0.0.0.0 --port 8001
```

Open the API documentation at `http://localhost:8001/docs`, or run the chat UI:

```bash
pip install streamlit requests
API_URL=http://localhost:8001/chat streamlit run deployment/frontend/app.py
```

Set `HF_TOKEN` for private or authenticated Hugging Face access:

```bash
export HF_TOKEN="your_token"
```

## Main Configurations

- `configs/model_config.yaml`: base model and loading settings
- `configs/lora_config.yaml`: LoRA rank, alpha, and target modules
- `configs/qlora_config.yaml`: 4-bit quantization and QLoRA settings
- `configs/training_config.yaml`: batch size, epochs, learning rate, and logging

