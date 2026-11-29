# ============================================================
# COMPARACAO VISUAL DE DOIS PRINTS (PNG/JPG) DO GRAFICO
# ============================================================
from __future__ import annotations

import io

from PIL import Image, ImageChops, ImageOps

MAX_LADO = 2400          # limita o tamanho para nao pesar no celular


def abrir(raw: bytes) -> Image.Image:
    """Abre a imagem enviada (respeitando a rotacao do EXIF) e converte para RGB."""
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > MAX_LADO:
        img.thumbnail((MAX_LADO, MAX_LADO))
    return img


def tamanhos_diferentes(a: Image.Image, b: Image.Image, tol: float = 0.03) -> bool:
    return abs(a.width - b.width) / a.width > tol or abs(a.height - b.height) / a.height > tol


def alinhar(a: Image.Image, b: Image.Image) -> Image.Image:
    """Redimensiona B para o tamanho de A (sobreposicao e diferenca exigem o mesmo tamanho)."""
    return b if b.size == a.size else b.resize(a.size, Image.LANCZOS)


def misturar(a: Image.Image, b: Image.Image, alpha: float) -> Image.Image:
    """alpha = 0 mostra so A; alpha = 1 mostra so B."""
    return Image.blend(a, alinhar(a, b), max(0.0, min(1.0, alpha)))


def diferenca(a: Image.Image, b: Image.Image, realce: float = 3.0) -> Image.Image:
    """Mapa do que mudou: preto = igual; claro/colorido = diferente (com realce para facilitar a leitura)."""
    d = ImageChops.difference(a, alinhar(a, b))
    return d.point(lambda v: min(255, int(v * realce)))


def percentual_mudado(a: Image.Image, b: Image.Image, limiar: int = 24) -> float:
    """% de pixels que mudaram de forma perceptivel (so um indicador grosseiro)."""
    d = ImageChops.difference(a, alinhar(a, b)).convert("L")
    h = d.histogram()
    return 100.0 * sum(h[limiar:]) / (d.width * d.height)
