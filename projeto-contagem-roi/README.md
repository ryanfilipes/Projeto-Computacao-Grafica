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

## 3. Estrutura do Repositório
```text
projeto-contagem-roi/
├── app.py                     # Interface interativa em Streamlit
├── requirements.txt           # Dependências do projeto
├── data_samples/              # Amostras de imagem para teste
├── docs/                      # Prints e evidências de execução
└── src/
    ├── acquisition/           # Carregamento de imagem, vídeo e webcam
    ├── preprocessing/         # Letterbox, CLAHE e filtro bilateral
    ├── models/                # Inferência YOLO e filtragem espacial por ROI
    ├── visualization/         # Renderização HUD, caixas e tríptico comparativo
    └── metrics/               # Métricas de desempenho e acurácia de contagem
4. Instalação e Execução
Requer Python 3.10+ (testado em Python 3.12 com NumPy 2.x para compatibilidade entre pyarrow e streamlit).

Bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
pip install --upgrade "numpy>=2.0,<2.3"
streamlit run app.py
5. Resultados, Limitações e Aprendizados
Validação com imagem sintética vs. cena real: A imagem sintética padrão (demo_bancada.png) valida o carregamento, o pré-processamento e a máscara da ROI, enquanto imagens reais de prateleiras/embalagens ativam a detecção dos pesos pré-treinados no dataset COCO (yolo11n.pt).

Sensibilidade ao limiar de confiança (conf) e domínio: Como os modelos base do COCO não foram treinados especificamente para embalagens comerciais variadas, itens muito próximos ou fora das classes padrão exigem ajuste fino do limiar de confiança (entre 0.15 e 0.35) ou fine-tuning em dataset próprio para maior cobertura.

Tipagem e compatibilidade de ambiente: Foram aplicadas conversões explícitas (int, float) entre os parâmetros da interface e os módulos de processamento/renderização, além do alinhamento entre pyarrow e numpy>=2.0 para exibição da tabela de detecções no Streamlit.

6. Evidências de Execução
Os prints da interface, do comparativo de pré-processamento e da tabela de detecções estão disponíveis na pasta docs/.