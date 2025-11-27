# Real-Time AM/FM Modulation and Demodulation (Python + PySide6)

Este projeto implementa um aplicativo simples de **modulação e demodulação AM/FM em tempo real**, utilizando:

- **PySide6** (interface gráfica)
- **sounddevice** (captura e reprodução de áudio)
- **SciPy** (processamento DSP)
- **NumPy** (operações vetoriais)

A modulação FM segue exatamente o método descrito no artigo:

🔗 https://epxx.co/artigos/fmmodulation_pt.html

Inclui:

✔ Captura de áudio em tempo real  
✔ Modulação AM ou FM  
✔ Reprodução do sinal modulado  
✔ Salvamento automático ao parar  
✔ Implementação de FM real (integral da baseband)  
✔ Demodulação utilizando Hilbert + unwrap + derivada da fase  

---
