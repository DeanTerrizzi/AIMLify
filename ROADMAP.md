# Roadmap

AIMLify grows with every release. This is the current plan; suggestions and contributions are welcome via GitHub issues.

## Shipped in 0.1.0: First Epoch

Five tracks and 116 lessons (Input Layer, Hidden Layers, The Forge, Latent Space and Output Layer), 42 interactive labs, 123 Python exercises, three PyTorch notebooks on Colab, 165 practice problems, 184 flashcards, four interview drills and mock interviews for six roles, on macOS, Windows, Android, iPhone and iPad.

## The five pillars

Every release moves at least one of these forward.

### 1. Depth: more of the field

- Computer vision in depth: detection, segmentation and vision transformers
- Multimodal models: CLIP-style contrastive learning, vision–language models, speech
- Graph neural networks and recommendation deep dives
- Time-series forecasting and causal inference for ML
- Privacy and federated learning; AI safety evaluations and red-teaming
- Agents in depth: planning, memory, multi-agent systems and their evaluation

### 2. Labs: see it move

- Backpropagation step by step through a computation graph
- Beam search versus sampling, side by side
- LoRA rank and quality trade-offs; speculative decoding acceptance
- Mixture-of-experts routing and load balancing
- A reward-model and DPO playground
- Sparse-autoencoder features on a toy model

### 3. Practice: interview-ready

- A timed coding track with an in-app judge and difficulty ladders
- A guided ML system design simulator that asks follow-up questions
- More problem sets for every mock-interview role
- A behavioural story builder for the STAR method

### 4. Projects: proof of skill

Guided, portfolio-grade capstones with Colab notebooks, rubrics and write-up templates:

- Fine-tune a small open model with LoRA and evaluate it honestly
- Build, measure and improve a RAG system with a golden dataset
- Train a small diffusion model from scratch
- Deploy a model with monitoring, drift alerts and a rollback plan

### 5. The app: everywhere, smoothly

- Downloadable content packs so new lessons arrive without reinstalling
- Optional progress sync between devices (desktop and phone)
- Google Play, TestFlight and App Store listings
- Signed and notarised macOS builds; a signed Windows installer
- An offline bundle of the Python runtime
- Notes and highlights inside lessons
- Linux builds (AppImage) and localisation

## How releases work

Each release bumps the version, adds a "What's new" entry (shown in-app) and publishes the desktop and mobile apps through GitHub Actions. New lessons, labs and problems are tagged with the version they were `added` in and get a **NEW** badge.
