# Pré Processamento

O objetivo aqui é executar as transformações morfológicas de remoção de ruido e preparação da imagem/áudio para a extração
de características visuais, principalmente.

> Todos os métodos usados serão automatizados, métodos manuais ainda não foram utilizados.
> Serão pensados apenas para características visuais, e não de áudio.

## Métodos
- Padronização de tempo concatenando o áudio em si mesmo, ou realizando cortes (40 segundos de padrão);
- Geração de espectrogramas (mel-log), separação de harmônica e percussiva;
- Remoção de ruidos por operações morfológicas no dominio de espaço (Sobel, Prewitt) e frequência (passa-baixa e passa alta ideais, gaussianos e Butterworth).
- Segmentação em janelas, não importando localização de áudio.
    - O objetivo aqui é dividir a imagem em diversas janelas (40 por padrão) para análisa-las individualmente na extração.

Ao final teremos diversas *Represetações Visuais* para extração de características.

## Referências
```
PRIYADARSHANI, N.; MARSLAND, S.; CASTRO, I. Automated birdsong recognition in
complex acoustic environments: a review. Journal of Avian Biology, Wiley Online Library, v. 49,
n. 2, p. jav–01447, 2018.
```
```
NANNI, L. et al. Bird and whale species identification using sound images. IET Computer
Vision, The Institution of Engineering and Technology, v. 11, n. 8, p. 638–646, 2017. ISSN
1751-9632.
```
```
RUIZ-MUñOZ, J. F. et al. Automatic segmentation of audio signal in bird species identification.
IEEE/ACM Transactions on Audio, Speech, and Language Processing, IEEE, v. 22, n. 12, p.
1801–1812, 2014.
```