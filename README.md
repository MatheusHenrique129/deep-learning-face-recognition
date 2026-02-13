## 🎭 Deep Learning Face Recognition

Sistema completo de reconhecimento facial com CNN e detecção de emoções, desenvolvido do zero com TensorFlow/Keras e DeepFace. O projeto demonstra domínio de visão computacional, engenharia de dados e comunicação de resultados — ideal para portfólio profissional.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/tensorflow-2.15+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

---

## 📋 Índice

- [Sobre o Projeto](#-sobre-o-projeto)
- [Principais Funcionalidades](#-principais-funcionalidades)
- [Arquitetura e Técnicas](#-arquitetura-e-técnicas)
- [Estrutura do Repositório](#-estrutura-do-repositório)
- [Instalação e Uso](#-instalação-e-uso)
- [Dataset](#-dataset)
- [Resultados e Gráficos](#-resultados-e-gráficos)
- [Aprendizados e Próximos Passos](#-aprendizados-e-próximos-passos)
- [Tecnologias](#-tecnologias)
- [Contato](#-contato)

---

## 🎯 Sobre o Projeto

- Treinei um modelo CNN do zero para reconhecer pessoas específicas e rejeitar desconhecidos.
- Integrei o DeepFace para detectar emoções em cada predição.
- Construi relatórios visuais detalhados que mostram a decisão do modelo, todas as probabilidades, gap, entropia e análise de emoções.

> **Objetivo pessoal:** criar um case completo de visão computacional para portfólio, cobrindo da preparação dos dados à explicação das métricas.

---

## ✨ Principais Funcionalidades

- **Treinamento robusto**: data augmentation, class weights, callbacks (ModelCheckpoint, EarlyStopping, ReduceLROnPlateau).
- **Predição transparente**: `predict.py` mostra exatamente o que o modelo decidiu sem filtros adicionais.
- **Relatórios automáticos**: gráficos por imagem (barras, pizza, emoções) e relatório consolidado.
- **Diagnósticos completos**: matriz de confusão, histórico de treinamento, métricas Top-2, análise de overfitting.
- **Organização profissional**: README bilíngue, licença MIT, requirements atualizados e `.gitignore` preparado.

---

## 🧠 Arquitetura e Técnicas

- CNN personalizada com três blocos convolucionais + GlobalAveragePooling.
- Dropout progressivo (0.15–0.30) para controlar overfitting.
- Data augmentation leve (rotação, deslocamento, zoom, flip horizontal).
- Class weights calculados automaticamente para balancear classes.
- Métricas monitoradas: Accuracy, Loss, Precision, Recall, AUC e Top-2 Accuracy.
- Detecção de emoções com DeepFace (`actions=['emotion']`, `enforce_detection=False`).

---

## 🗂 Estrutura do Repositório

```
.
├── main.py                 # Treinamento completo do modelo
├── predict.py              # Predição, análise e relatórios
├── models/                 # Modelos treinados (.keras)
├── results/                # Relatórios (analysis_*.png, summary)
├── requirements.txt        # Dependências
├── README.md               # Este documento (PT-BR)
├── README.en.md            # Versão em inglês
├── LICENSE                 # Licença MIT
└── .gitignore              # Regras para ignorar dados/modelos
```

> A pasta `data/` (ou `imgs/`) não é versionada por conter ~3GB de imagens particulares. Veja abaixo como montar o dataset.

---

## ⚙️ Instalação e Uso

### 1. Clonar o repositório
```bash
git clone https://github.com/MatheusHenrique129/deep-learning-face-recognition.git
cd deep-learning-face-recognition
```

### 2. Criar ambiente e instalar dependências
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Rodar o treinamento
```bash
python main.py
```
- Detecta classes automaticamente na pasta `imgs/`
- Salva `models/best_face_recognition_model.keras`
- Gera `graphs/training_history_detailed.png` e `graphs/confusion_matrix.png`

### 4. Executar predições e relatórios
```bash
python predict.py
```
- Analisa imagens em `imgs/predict/`
- Salva relatórios em `results/analysis_*.png` e `results/summary_report.png`

---

## 🗂 Dataset

- Estrutura recomendada:
  ```
  imgs/
    ├── bruna/
    ├── kaiky/
    ├── matheus/
    ├── desconhecido/
    └── predict/
  ```
- Cada classe possui ~200 imagens com variações de ângulo, iluminação e expressão.
- A classe `desconhecido/` contém rostos extras para o modelo aprender a rejeitar pessoas novas.
- A pasta `predict/` guarda as fotos usadas pelo script de análise.
- Por privacidade e tamanho, o dataset não está no repositório. Recomendo montar o seu seguindo essas orientações.

---

## Resultados e Gráficos (exemplo)

| Métrica            | Treino | Validação | Gap  |
|--------------------|--------|-----------|------|
| Accuracy           | 99.2%  | 96.8%     | 2.4% |
| Precision          | 99.1%  | 96.5%     | 2.6% |
| Recall             | 99.3%  | 96.7%     | 2.6% |
| F1-Score (weighted)| 99.2%  | 96.6%     | 2.6% |
| Top-2 Accuracy     | 100%   | 99.7%     | 0.3% |

### Visualizações geradas automaticamente
- `reports/training_history_detailed.png`
- `reports/confusion_matrix.png`
- `results/analysis_*.png` (um para cada imagem testada)
- `results/summary_report.png`

---

## 📚 Aprendizados e Próximos Passos

### O que exercitei
- Construção de CNN custom em cenário de dados limitados.
- Balanceamento com class weights e monitoramento de overfitting.
- Integração com modelos pré-treinados (DeepFace) em pipeline proprietário.

---

## 🧰 Tecnologias

- Python 3.11
- TensorFlow 2.15 + tf-keras 2.20
- NumPy, scikit-learn, DeepFace
- OpenCV, Pillow
- Matplotlib, Seaborn
- rarfile

---

> Se este projeto te ajudou ou te inspirou, considere deixar uma ⭐ no repositório!

---

MIT License © 2025 Matheus Henrique Santos da Silva
