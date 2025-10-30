import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
import io

st.set_page_config(page_title="Análise de Áudio com FFT", layout="wide")

st.title("🎵 Sistema Web de Análise de Áudio com FFT e Filtros Digitais")
st.markdown("**Projeto de Processamento Digital de Sinais - IFCE**")
st.markdown("**Implementação dos algoritmos do zero (sem scipy.signal)**")
st.markdown("---")

def fft_recursive(x):
    """
    Implementação recursiva da FFT usando o algoritmo de Cooley-Tukey
    """
    N = len(x)
    
    if N <= 1:
        return x
    
    even = fft_recursive(x[0::2])
    odd = fft_recursive(x[1::2])
    
    T = np.exp(-2j * np.pi * np.arange(N) / N)
    
    return np.concatenate([even + T[:N//2] * odd,
                          even + T[N//2:] * odd])

def compute_fft(signal):
    """
    Prepara o sinal e calcula a FFT
    """
    N = len(signal)
    next_pow2 = 2**int(np.ceil(np.log2(N)))
    signal_padded = np.zeros(next_pow2, dtype=complex)
    signal_padded[:N] = signal
    
    return fft_recursive(signal_padded)

def compute_fft_freq(N, sample_rate):
    """
    Calcula as frequências correspondentes à FFT
    """
    return np.arange(N) * sample_rate / N


def design_fir_lowpass(cutoff_freq, sample_rate, num_taps=51):
    """
    Projeta um filtro FIR passa-baixa usando o método da janela (Hamming)
    """
    nyquist = sample_rate / 2
    cutoff_normalized = cutoff_freq / nyquist
    
    n = np.arange(num_taps)
    center = (num_taps - 1) / 2
    h = np.sinc(2 * cutoff_normalized * (n - center))
    
    window = 0.54 - 0.46 * np.cos(2 * np.pi * n / (num_taps - 1))
    h = h * window
    
    h = h / np.sum(h)
    
    return h

def design_fir_highpass(cutoff_freq, sample_rate, num_taps=51):
    """
    Projeta um filtro FIR passa-alta usando inversão espectral
    """
    h_lp = design_fir_lowpass(cutoff_freq, sample_rate, num_taps)
    
    h_hp = -h_lp
    h_hp[num_taps // 2] += 1  
    
    return h_hp

def design_fir_notch(freq_to_remove, sample_rate, num_taps=51, bandwidth=100):
    """
    Projeta um filtro FIR notch (rejeita-faixa)
    Combina passa-baixa e passa-alta
    """
    h_lp = design_fir_lowpass(freq_to_remove - bandwidth/2, sample_rate, num_taps)
    h_hp = design_fir_highpass(freq_to_remove + bandwidth/2, sample_rate, num_taps)
    
    h_notch = h_lp + h_hp
    
    return h_notch

def apply_fir_filter(signal, filter_coefs):
    """
    Aplica filtro FIR por convolução
    """
    N = len(signal)
    M = len(filter_coefs)
    output = np.zeros(N)
    
    for n in range(N):
        for k in range(M):
            if n - k >= 0:
                output[n] += filter_coefs[k] * signal[n - k]
    
    return output

def design_iir_butterworth_lowpass(cutoff_freq, sample_rate, order=2):
    """
    Projeta filtro IIR Butterworth passa-baixa de 2ª ordem usando transformação bilinear
    Retorna coeficientes [b0, b1, b2], [a0, a1, a2]
    """
    nyquist = sample_rate / 2
    wc = cutoff_freq / nyquist 
    
    omega_c = 2 * sample_rate * np.tan(np.pi * wc / sample_rate)
    
    k = np.tan(np.pi * wc / 2)
    k2 = k * k
    norm = 1 + np.sqrt(2) * k + k2
    
    b0 = k2 / norm
    b1 = 2 * b0
    b2 = b0
    
    a0 = 1
    a1 = 2 * (k2 - 1) / norm
    a2 = (1 - np.sqrt(2) * k + k2) / norm
    
    return np.array([b0, b1, b2]), np.array([a0, a1, a2])

def apply_iir_filter(signal, b, a):
    """
    Aplica filtro IIR usando equação de diferenças
    y[n] = b[0]*x[n] + b[1]*x[n-1] + b[2]*x[n-2] - a[1]*y[n-1] - a[2]*y[n-2]
    """
    N = len(signal)
    output = np.zeros(N)
    
    for n in range(N):
        output[n] = b[0] * signal[n]
        if n >= 1:
            output[n] += b[1] * signal[n-1]
        if n >= 2:
            output[n] += b[2] * signal[n-2]
        
        if n >= 1:
            output[n] -= a[1] * output[n-1]
        if n >= 2:
            output[n] -= a[2] * output[n-2]
    
    return output


def plot_waveform(audio_data, sample_rate, title="Forma de Onda"):
    """Plota a forma de onda do sinal de áudio"""
    time = np.linspace(0, len(audio_data) / sample_rate, num=len(audio_data))
    
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(time, audio_data, linewidth=0.5)
    ax.set_xlabel('Tempo (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return fig

def plot_fft_result(audio_data, sample_rate, title="Espectro de Frequências (FFT)"):
    """Calcula e plota a FFT do sinal usando implementação própria"""
    yf = compute_fft(audio_data)
    N = len(yf)
    xf = compute_fft_freq(N, sample_rate)
    
    half_N = N // 2
    xf_pos = xf[:half_N]
    yf_pos = 2.0/len(audio_data) * np.abs(yf[:half_N])
    
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(xf_pos, yf_pos, linewidth=0.5)
    ax.set_xlabel('Frequência (Hz)')
    ax.set_ylabel('Magnitude')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, sample_rate/2])
    return fig

def normalize_audio(audio_data):
    """Normaliza o áudio para evitar clipping"""
    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        return audio_data / max_val
    return audio_data


uploaded_file = st.file_uploader("📁 Faça upload de um arquivo de áudio (.wav)", type=['wav'])

if uploaded_file is not None:
    sample_rate, audio_data = wavfile.read(uploaded_file)
    
    if len(audio_data.shape) == 2:
        audio_data = np.mean(audio_data, axis=1)
    
    audio_data = audio_data.astype(float)
    audio_data = normalize_audio(audio_data)
    
    st.success(f"✅ Áudio carregado com sucesso! Taxa de amostragem: {sample_rate} Hz")
    
    duration = len(audio_data) / sample_rate
    st.info(f"📊 Duração: {duration:.2f} segundos | Amostras: {len(audio_data)}")
    
    st.subheader("🔊 Áudio Original")
    uploaded_file.seek(0)
    st.audio(uploaded_file, format='audio/wav')
    
    st.subheader("📈 Forma de Onda Original")
    fig_original = plot_waveform(audio_data, sample_rate, "Sinal Original")
    st.pyplot(fig_original)
    
    st.subheader("📊 Espectro de Frequências Original (FFT - Implementação Própria)")
    with st.spinner("Calculando FFT..."):
        fig_fft_original = plot_fft_result(audio_data, sample_rate, "Espectro Original")
        st.pyplot(fig_fft_original)
    
    st.markdown("---")
    
    st.header("🎛️ Aplicar Filtros Digitais (Implementação Própria)")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        filter_implementation = st.radio(
            "Implementação do Filtro",
            ["FIR (Finite Impulse Response)", "IIR (Infinite Impulse Response)"]
        )
        
        filter_type = st.selectbox(
            "Tipo de Filtro",
            ["Nenhum", "Passa-Baixa", "Passa-Alta", "Notch (Rejeita-Faixa)"]
        )
        
        if filter_type != "Nenhum":
            if filter_implementation == "FIR (Finite Impulse Response)":
                num_taps = st.slider("Número de Taps (ordem do filtro)", 11, 101, 51, step=10)
                
                if filter_type in ["Passa-Baixa", "Passa-Alta"]:
                    cutoff = st.slider("Frequência de Corte (Hz)", 100, sample_rate//2, 1000)
                elif filter_type == "Notch (Rejeita-Faixa)":
                    freq_notch = st.slider("Frequência a Remover (Hz)", 50, sample_rate//2, 1000)
                    bandwidth = st.slider("Largura de Banda (Hz)", 50, 500, 100)
            
            else:  # IIR
                st.info("Filtro Butterworth de 2ª ordem")
                
                if filter_type == "Passa-Baixa":
                    cutoff = st.slider("Frequência de Corte (Hz)", 100, sample_rate//2, 1000)
                else:
                    st.warning("IIR Passa-Alta e Notch: use FIR para melhor resultado")
    
    with col2:
        if filter_type != "Nenhum":
            with st.spinner("Aplicando filtro..."):
                if filter_implementation == "FIR (Finite Impulse Response)":
                    if filter_type == "Passa-Baixa":
                        h = design_fir_lowpass(cutoff, sample_rate, num_taps)
                        filtered_audio = apply_fir_filter(audio_data, h)
                        st.info(f"🔽 Filtro FIR Passa-Baixa aplicado ({num_taps} taps, corte em {cutoff} Hz)")
                        
                    elif filter_type == "Passa-Alta":
                        h = design_fir_highpass(cutoff, sample_rate, num_taps)
                        filtered_audio = apply_fir_filter(audio_data, h)
                        st.info(f"🔼 Filtro FIR Passa-Alta aplicado ({num_taps} taps, corte em {cutoff} Hz)")
                        
                    elif filter_type == "Notch (Rejeita-Faixa)":
                        h = design_fir_notch(freq_notch, sample_rate, num_taps, bandwidth)
                        filtered_audio = apply_fir_filter(audio_data, h)
                        st.info(f"🚫 Filtro FIR Notch aplicado ({num_taps} taps, removendo {freq_notch}±{bandwidth/2} Hz)")
                
                else:  # IIR
                    if filter_type == "Passa-Baixa":
                        b, a = design_iir_butterworth_lowpass(cutoff, sample_rate, order=2)
                        filtered_audio = apply_iir_filter(audio_data, b, a)
                        st.info(f"🔽 Filtro IIR Butterworth Passa-Baixa aplicado (ordem 2, corte em {cutoff} Hz)")
                    else:
                        st.error("Apenas Passa-Baixa disponível para IIR nesta implementação")
                        filtered_audio = audio_data
                
                filtered_audio = normalize_audio(filtered_audio)
                
            st.markdown("---")
            
            st.subheader("📈 Comparação: Original vs Filtrado")
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                st.markdown("**Sinal Original**")
                fig_orig = plot_waveform(audio_data, sample_rate, "Original")
                st.pyplot(fig_orig)
                
            with col_b:
                st.markdown("**Sinal Filtrado**")
                fig_filt = plot_waveform(filtered_audio, sample_rate, "Filtrado")
                st.pyplot(fig_filt)
            
            st.subheader("📊 Comparação de Espectros (FFT)")
            
            col_c, col_d = st.columns(2)
            
            with col_c:
                st.markdown("**Espectro Original**")
                with st.spinner("Calculando FFT..."):
                    fig_fft_orig = plot_fft_result(audio_data, sample_rate, "FFT Original")
                    st.pyplot(fig_fft_orig)
                
            with col_d:
                st.markdown("**Espectro Filtrado**")
                with st.spinner("Calculando FFT..."):
                    fig_fft_filt = plot_fft_result(filtered_audio, sample_rate, "FFT Filtrado")
                    st.pyplot(fig_fft_filt)
            
            st.markdown("---")
            st.subheader("💾 Download do Áudio Processado")
            
            filtered_audio_int = np.int16(filtered_audio * 32767)
            
            buffer = io.BytesIO()
            wavfile.write(buffer, sample_rate, filtered_audio_int)
            buffer.seek(0)
            
            st.audio(buffer, format='audio/wav')
            
            buffer.seek(0)
            st.download_button(
                label="⬇️ Baixar Áudio Filtrado",
                data=buffer,
                file_name="audio_filtrado.wav",
                mime="audio/wav"
            )

else:
    st.info("👆 Faça upload de um arquivo .wav para começar a análise")
    
    st.markdown("""
    ### 📖 Como usar:
    1. **Upload**: Carregue um arquivo de áudio no formato .wav
    2. **Visualização**: Observe a forma de onda e o espectro de frequências original
    3. **Filtragem**: Selecione o tipo de implementação (FIR ou IIR) e configure o filtro
    4. **Análise**: Compare os resultados antes e depois da filtragem
    5. **Download**: Baixe o áudio processado
    
    ### 🎛️ Implementações:
    - **FFT**: Algoritmo de Cooley-Tukey (recursivo)
    - **Filtros FIR**: Método da janela (Hamming) com convolução manual
    - **Filtros IIR**: Butterworth com transformação bilinear
    
    ### 📚 Algoritmos implementados do zero:
    ✅ FFT recursiva (Cooley-Tukey)  
    ✅ Projeto de filtros FIR (janela de Hamming)  
    ✅ Convolução para aplicação de FIR  
    ✅ Projeto de filtros IIR Butterworth  
    ✅ Equação de diferenças para IIR  
    """)

st.markdown("---")
st.markdown("**Desenvolvido por:** Luiz Henrique Teixeira Viana | **Instituto:** IFCE")
st.markdown("**Disciplina:** Processamento Digital de Sinais")
st.markdown("*Todos os algoritmos de FFT e filtragem foram implementados do zero*")