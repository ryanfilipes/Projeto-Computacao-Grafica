# Sistema Interativo de Contagem e Conferência de Itens com Visão Computacional e ROI

Projeto Final da disciplina de **Computação Gráfica** (Prof. Pedro Cândido).

## 1. Problema e Objetivo
Automatizar a contagem e conferência visual de itens em bancadas, prateleiras ou zonas de triagem, distinguindo objetos posicionados dentro de uma **Região de Interesse (ROI)** configurável em tempo real.

## 2. Arquitetura da Pipeline
1. **Aquisição (`src/acquisition/loader.py`)**: Leitura e validação de imagens locais, uploads, quadros de vídeo ou webcam.
2. **Pré-processamento (`src/preprocessing/image_prep.py`)**:
   - Redimensionamento mantendo proporção (*aspect ratio*) com *letterbox padding*.
   - Equalização adaptativa de contraste (CLAHE no canal L do espaço CIELAB).
   - Filtragem bilateral para suavização de ruído preservando bordas.
3. **Análise Visual (`src/models/detector.py`)**: Detecção de objetos via Ultralytics YOLO (`yolo11n.pt` / `yolov8n.pt`) e verificação espacial por centroide dentro da ROI.
4. **Representação Gráfica (`src/visualization/renderer.py`)**: Composição por camadas com transparência (*alpha blending*), caixas delimitadoras, centroides, placar HUD e visualização comparativa em 3 etapas.
5. **Avaliação (`src/metrics/evaluator.py`)**: Cálculo de latência (ms), FPS estimado, erro absoluto de contagem e acurácia frente a gabarito.

## 3. Instalação e Execução
Requer **Python 3.10+**.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py