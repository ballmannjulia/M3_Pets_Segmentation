##Segmentação de Pets com K-Means (Oxford-IIIT Pet)

1. Pré-requisitos

* Python 3.8+
* pip
* Bibliotecas (serão instaladas pelo requirements.txt):
*   numpy, opencv-python, scikit-learn, matplotlib, tqdm

2. Estrutura de pastas

Dentro de M3-pets-segmentation/:

main.py
requirements.txt
data/
  images/
  annotations/
    trimaps/

3. Configurar ambiente
cd M3-pets-segmentation

python -m venv .venv
source .venv/bin/activate     # (Linux/Mac/WSL)
# .venv\Scripts\Activate.ps1  # (Windows PowerShell)

pip install --upgrade pip
pip install -r requirements.txt 

4. Baixar dataset
mkdir -p data
cd data
wget http://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
wget http://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz
tar -xzf images.tar.gz
tar -xzf annotations.tar.gz
cd ..

5. Rodar o programa

Execução normal: python main.py

Com menos imagens (teste rápido): python main.py --num_images 200

Parâmetros opcionais:
--data_root (pasta dos dados, padrão data)
--out_dir (pasta de saída, padrão outputs)