# Handwritten Text Recognition & Cross-out Synthesis Toolkit

This repository accompanies our research work and provides implementations and usage pipelines for multiple Handwritten Text Recognition (HTR) models, along with a utility for synthetic cross-out generation on handwritten text images.

## 📌 Overview

The repository is organized into two main components:

- **HTR Models**: Three different architectures for handwritten text recognition, adapted for streamlined usage and experimentation.
- **Cross-out Generator**: A tool to synthetically apply cross-outs to handwritten text images for data augmentation and robustness testing.

---

## 📂 Repository Structure

```
.
├── HTR/
│   ├── HTR-CRNN-BestPractice/
│   ├── HTR-Seq2Seq/
│   └── HTR-CharacterSpotting_YOLOv8/
│
├── Cross-out Generator/
│
└── README.md
```

---

## 🧠 HTR Models

The `HTR/` directory contains three different handwritten text recognition approaches:

### 1. HTR-CRNN-BestPractice
- Based on Convolutional Recurrent Neural Networks (CRNN)
- Optimized for robust sequence recognition

### 2. HTR-Seq2Seq
- Sequence-to-sequence architecture
- Suitable for flexible transcription tasks

### 3. HTR-CharacterSpotting_YOLOv8
- Character-level detection using YOLOv8
- Focuses on spotting and recognizing individual characters

Each model directory includes:
- A dedicated `README.md`
- Usage instructions
- Proper attribution to the original authors

> ⚠️ Note: The implementations are adapted from existing works with minor modifications primarily focused on usability and integration.

---

## ✏️ Cross-out Generator

The `Cross-out Generator/` module provides functionality to:

- Add synthetic cross-outs over handwritten text images
- Simulate real-world document corrections
- Enhance dataset variability for training and evaluation

This tool is particularly useful for:
- Robustness testing of HTR systems
- Data augmentation pipelines

---

## 🚀 Getting Started

1. Clone the repository:
   ```bash
   git clone <your-repo-link>
   cd <repo-name>
   ```

2. Navigate to the desired module:
   - For HTR models: `HTR/<model-name>/`
   - For augmentation: `Cross-out Generator/`

3. Follow the instructions in each module’s `README.md`

---

## 📖 Credits

This repository builds upon previously published work.  
Each model retains credit to its original authors within its respective directory.

If you use this repository, please also cite the original works referenced in each module.

---

## ⚖️ License

Please refer to the individual model directories for licensing details, as they may inherit licenses from the original implementations.

---

## 🤝 Contributions

Contributions, issues, and suggestions are welcome.  
Feel free to open a pull request or issue for improvements.

---

## 📬 Contact

For questions or collaboration inquiries, please reach out via the repository issues or contact the author(s) of the accompanying paper.
