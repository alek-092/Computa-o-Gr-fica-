# ============================================================
# Exemplo Educacional: Pipeline de Processamento de Imagens
# Imagem: Células Humanas em Mitose (Biologia/Medicina)
# ============================================================

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi

from skimage import data, exposure, filters, morphology, segmentation, measure, feature, util
from skimage.morphology import disk

# ------------------------------------------------------------
# 1. Carregamento da Imagem
# ------------------------------------------------------------
# Carregamos a imagem de microscopia (já vem em tons de cinza)
img_original = data.human_mitosis()

# Convertendo para float (0 a 1) para padronizar os cálculos
img_float = util.img_as_float(img_original)

# ------------------------------------------------------------
# 2. Pré-processamento e Realce
# ------------------------------------------------------------
# Melhorando o contraste para destacar os núcleos das células do fundo
img_clahe = exposure.equalize_adapthist(img_float, clip_limit=0.04)

# Filtro Gaussiano: Tecido biológico tem muita variação de textura.
# Usamos um sigma um pouco maior (1.5) para suavizar o fundo celular.
img_gaussiana = filters.gaussian(img_clahe, sigma=1.5)

# Filtro de Mediana: Ótimo para remover ruídos do microscópio sem borrar as células
img_mediana = filters.median(util.img_as_ubyte(img_clahe), disk(3))

# ------------------------------------------------------------
# 3. Segmentação (Limiarização)
# ------------------------------------------------------------
# Células (núcleos) são mais brilhantes que o fundo escuro
limiar_otsu = filters.threshold_otsu(img_clahe)
mascara_celulas = img_clahe > limiar_otsu

# Limpeza rigorosa: o microscópio capta muita sujeira pequena.
# Aumentamos o min_size para garantir que só os núcleos reais fiquem.
mascara_limpa = morphology.remove_small_objects(mascara_celulas, min_size=120)

# Limiarização Local: Excelente se a iluminação do microscópio for irregular
tamanho_bloco = 45
limiar_local = filters.threshold_local(img_clahe, block_size=tamanho_bloco, offset=0.02)
mascara_local = img_clahe > limiar_local

# ------------------------------------------------------------
# 4. Transformação Watershed (O Salvador da Biologia)
# ------------------------------------------------------------
# Calcula a distância do centro da célula até a borda
mapa_distancia = ndi.distance_transform_edt(mascara_limpa)

# Encontra os núcleos (centros) isolados. min_distance garante que 
# não encontremos dois centros na mesma célula
coordenadas_picos = feature.peak_local_max(mapa_distancia, min_distance=10, labels=mascara_limpa.astype(int))

marcadores_booleanos = np.zeros(mapa_distancia.shape, dtype=bool)
if len(coordenadas_picos) > 0:
    marcadores_booleanos[tuple(coordenadas_picos.T)] = True
    
marcadores_rotulados = measure.label(marcadores_booleanos)

# O Watershed atua aqui como uma "faca", cortando as células grudadas bem no meio
resultado_watershed = segmentation.watershed(-mapa_distancia, marcadores_rotulados, mask=mascara_limpa)

# ------------------------------------------------------------
# 5. Extração de Atributos e Textura
# ------------------------------------------------------------
objetos_rotulados = measure.label(mascara_limpa)
propriedades_regioes = measure.regionprops(objetos_rotulados, intensity_image=img_clahe)

# LBP: Analisa a textura interna do núcleo da célula
textura_lbp = feature.local_binary_pattern(util.img_as_ubyte(img_clahe), P=8, R=1, method='uniform')

# Detecção de Blobs: Identifica os núcleos como estruturas circulares
blobs_detectados = feature.blob_log(img_clahe, min_sigma=4, max_sigma=15, num_sigma=10, threshold=0.1)

# ------------------------------------------------------------
# 6. Visualização dos Resultados
# ------------------------------------------------------------
fig, eixos = plt.subplots(2, 4, figsize=(16, 8))
eixos = eixos.ravel()

titulos = [
    'Original (Microscópio)', 'Contraste (CLAHE)', 'Filtro Mediana', 'Limiarização Local',
    'Mascara Limpa', 'Watershed (Células Separadas)', 'Textura Celular (LBP)', 'Detecção de Núcleos (Blobs)'
]

imagens = [
    img_original, img_clahe, img_mediana, mascara_local,
    mascara_limpa, resultado_watershed, textura_lbp, img_clahe
]

mapas_cor = ['gray', 'gray', 'gray', 'gray', 'gray', 'nipy_spectral', 'gray', 'gray']

for i in range(8):
    eixos[i].imshow(imagens[i], cmap=mapas_cor[i])
    eixos[i].set_title(titulos[i])
    eixos[i].axis('off')

# Desenhando os círculos verdes nas células detectadas
for blob in blobs_detectados:
    y, x, r = blob[0], blob[1], blob[2]
    circulo = plt.Circle((x, y), r, color='lime', linewidth=1.5, fill=False)
    eixos[7].add_patch(circulo)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 7. Relatório de Medidas
# ------------------------------------------------------------
print("--- Relatório de Análise Celular ---")
for idx, prop in enumerate(propriedades_regioes[:10], start=1):
    area = prop.area
    centro_y, centro_x = prop.centroid
    orientacao = prop.orientation
    print(f"Célula {idx:02d} | Área: {area:4d} px | Centro: ({centro_y:5.1f}, {centro_x:5.1f}) | Orientação: {orientacao:5.2f} rad")
