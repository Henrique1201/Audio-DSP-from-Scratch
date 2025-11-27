
import sys
import os
import threading
import queue
import numpy as np
from scipy.signal import butter, lfilter, hilbert
import scipy.io.wavfile as wav
import sounddevice as sd

from PySide6 import QtCore, QtWidgets
import pyqtgraph as pg

# Configurações / parâmetros
FS = 44100
CARRIER_DEFAULT = 12000.0   
F_DEV_DEFAULT = 2000.0       
CHUNK = 2048                 
LP_CUTOFF = 4000.0           
DTYPE = 'float32'


def butter_lowpass(data, cutoff=LP_CUTOFF, fs=FS, order=5):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype='low')
    return lfilter(b, a, data)

def am_mod_block(x, carrier_freq, fs):
    t = np.arange(len(x)) / fs
    return (1.0 + x) * np.cos(2*np.pi*carrier_freq*t)

def fm_mod_block(x, carrier_freq, fs, f_dev, phase_state):
    """
    FM modulation block with stateful phase accumulator.
    phase_state: dict with 'phase_acc' (scalar)
    Returns modulated block and updates phase_state.
    """
    x = x - np.mean(x)
    maxval = np.max(np.abs(x)) + 1e-9
    x = x / maxval 
    
    delta_phase = np.cumsum(x) * (2.0 * np.pi * f_dev / fs)
    t = np.arange(len(x)) / fs
    base = 2*np.pi*carrier_freq*t
    phase = phase_state.get('phase_acc', 0.0) + delta_phase
    out = np.cos(base + phase)
    phase_state['phase_acc'] = phase[-1]
    return out

def fm_demod_block(y, fs, f_dev, demod_state):
    """
    FM demodulation per-block. To keep continuity, uses demod_state['last_phase'].
    Returns demodulated audio block.
    """
    analytic = hilbert(y)
    inst_phase = np.unwrap(np.angle(analytic))
    
    last_phase = demod_state.get('last_phase', None)
    if last_phase is not None:
        inst_phase = np.concatenate(([last_phase], inst_phase))
        diff = np.diff(inst_phase)
    else:
        diff = np.diff(inst_phase)
        diff = np.append(diff, diff[-1])  
    audio = diff * (fs / (2.0 * np.pi * f_dev))
    if last_phase is not None:
        pass
    else:
        if len(audio) > len(y):
            audio = audio[:len(y)]
    demod_state['last_phase'] = inst_phase[-1]
    audio = butter_lowpass(audio, cutoff=LP_CUTOFF, fs=fs, order=5)
    return audio

def am_demod_block(x):
    env = np.abs(hilbert(x))
    env = env - np.mean(env)
    return butter_lowpass(env, cutoff=LP_CUTOFF, fs=FS)

class StreamWorker:
    def __init__(self, mode='modulate', mod_type='FM', carrier=CARRIER_DEFAULT, f_dev=F_DEV_DEFAULT):
        self.mode = mode  
        self.mod_type = mod_type 
        self.carrier = carrier
        self.f_dev = f_dev

        self.stream = None
        self.buffer_lock = threading.Lock()
        self.buffer = []  
        self.running = False
        self.phase_state = {'phase_acc': 0.0}
        self.demod_state = {'last_phase': None}
        self.latest_out_block = np.zeros(CHUNK, dtype=np.float32) 

    def start(self):
        if self.running:
            return
        self.running = True
        self.stream = sd.Stream(samplerate=FS, blocksize=CHUNK, dtype=DTYPE,
                                channels=1, callback=self.audio_callback, latency='low')
        self.stream.start()

    def stop(self):
        if not self.running:
            return
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass
        self.stream = None
        self.running = False
        self.phase_state = {'phase_acc': 0.0}
        self.demod_state = {'last_phase': None}

    def audio_callback(self, indata, outdata, frames, time, status):
        """
        sounddevice callback. indata,outdata are shape (frames, channels)
        """
        if status:
            pass
        x = indata[:, 0].astype(np.float32)
        if self.mode == 'modulate':
            if self.mod_type == 'AM':
                mod = am_mod_block(x, self.carrier, FS)
            else:  # FM
                mod = fm_mod_block(x, self.carrier, FS, self.f_dev, self.phase_state)
            out = mod.astype(np.float32)
            outdata[:, 0] = out
            with self.buffer_lock:
                self.buffer.append(out.copy())
            self.latest_out_block = out.copy()
        else:  # demodulate
            if self.mod_type == 'AM':
                dem = am_demod_block(x)
            else:
                dem = fm_demod_block(x, FS, self.f_dev, self.demod_state)
            out = dem.astype(np.float32)
            if len(out) < frames:
                out = np.pad(out, (0, frames - len(out)))
            outdata[:, 0] = out[:frames]
            self.latest_out_block = out[:frames].copy()
    

    def clear_buffer(self):
        with self.buffer_lock:
            self.buffer = []

    def save_buffer(self, filename='modulated.wav'):
        with self.buffer_lock:
            if not self.buffer:
                return False
            out = np.concatenate(self.buffer)
        out = out / (np.max(np.abs(out)) + 1e-9)
        wav.write(filename, FS, out.astype(np.float32))
        return True

    def save_array_to_wav(self, arr, filename, fs=FS):
        arr = arr / (np.max(np.abs(arr)) + 1e-9)
        wav.write(filename, fs, arr.astype(np.float32))

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AM/FM Real-Time DSP (Simple App)")
        self.resize(900, 600)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)

        tabs = QtWidgets.QTabWidget()
        layout.addWidget(tabs)

        tab_mod = QtWidgets.QWidget()
        tabs.addTab(tab_mod, "Modulação")
        mod_layout = QtWidgets.QVBoxLayout(tab_mod)

        controls = QtWidgets.QHBoxLayout()
        mod_layout.addLayout(controls)

        self.mod_type_combo = QtWidgets.QComboBox()
        self.mod_type_combo.addItems(["FM", "AM"])
        controls.addWidget(QtWidgets.QLabel("Tipo:"))
        controls.addWidget(self.mod_type_combo)

        self.carrier_spin = QtWidgets.QSpinBox()
        self.carrier_spin.setRange(1000, 20000)
        self.carrier_spin.setValue(int(CARRIER_DEFAULT))
        controls.addWidget(QtWidgets.QLabel("Carrier (Hz):"))
        controls.addWidget(self.carrier_spin)

        self.fdev_spin = QtWidgets.QSpinBox()
        self.fdev_spin.setRange(100, 5000)
        self.fdev_spin.setValue(int(F_DEV_DEFAULT))
        controls.addWidget(QtWidgets.QLabel("Deviation (Hz):"))
        controls.addWidget(self.fdev_spin)

        controls.addStretch()

        self.start_mod_btn = QtWidgets.QPushButton("Start Modulate")
        controls.addWidget(self.start_mod_btn)
        self.stop_mod_btn = QtWidgets.QPushButton("Stop")
        controls.addWidget(self.stop_mod_btn)
        self.save_mod_btn = QtWidgets.QPushButton("Save Modulated")
        controls.addWidget(self.save_mod_btn)

        self.plot_widget = pg.PlotWidget(title="Último bloco de saída (modulado/demodulado)")
        self.plot_curve = self.plot_widget.plot(pen='y')
        mod_layout.addWidget(self.plot_widget)

        tab_dem = QtWidgets.QWidget()
        tabs.addTab(tab_dem, "Demodulação")
        dem_layout = QtWidgets.QVBoxLayout(tab_dem)

        dem_controls = QtWidgets.QHBoxLayout()
        dem_layout.addLayout(dem_controls)

        self.dem_type_combo = QtWidgets.QComboBox()
        self.dem_type_combo.addItems(["FM", "AM"])
        dem_controls.addWidget(QtWidgets.QLabel("Tipo Demodulação:"))
        dem_controls.addWidget(self.dem_type_combo)

        self.start_dem_live_btn = QtWidgets.QPushButton("Start Demodulate (Live)")
        dem_controls.addWidget(self.start_dem_live_btn)
        self.stop_dem_btn = QtWidgets.QPushButton("Stop")
        dem_controls.addWidget(self.stop_dem_btn)

        dem_controls.addStretch()
        self.load_file_btn = QtWidgets.QPushButton("Load & Demodulate File")
        dem_controls.addWidget(self.load_file_btn)
        self.save_dem_btn = QtWidgets.QPushButton("Save Demodulated (Last)")
        dem_controls.addWidget(self.save_dem_btn)

        self.dem_plot_widget = pg.PlotWidget(title="Último bloco demodulado / arquivo demodulado")
        self.dem_plot_curve = self.dem_plot_widget.plot(pen='c')
        dem_layout.addWidget(self.dem_plot_widget)

        self.statusbar = self.statusBar()

        self.worker = None

        self.timer = QtCore.QTimer()
        self.timer.setInterval(60)  # ~16 FPS
        self.timer.timeout.connect(self.update_plot)
        self.timer.start()

        self.start_mod_btn.clicked.connect(self.start_modulate)
        self.stop_mod_btn.clicked.connect(self.stop_stream)
        self.save_mod_btn.clicked.connect(self.save_modulated)

        self.start_dem_live_btn.clicked.connect(self.start_demodulate_live)
        self.stop_dem_btn.clicked.connect(self.stop_stream)
        self.load_file_btn.clicked.connect(self.load_and_demodulate_file)
        self.save_dem_btn.clicked.connect(self.save_last_demodulated)

        self.last_demodulated = None

    def start_modulate(self):
        if self.worker and self.worker.running:
            self.statusbar.showMessage("Stream já em execução. Pare antes.")
            return
        mtype = self.mod_type_combo.currentText()
        carrier = float(self.carrier_spin.value())
        fdev = float(self.fdev_spin.value())
        self.worker = StreamWorker(mode='modulate', mod_type=mtype, carrier=carrier, f_dev=fdev)
        try:
            self.worker.start()
            self.statusbar.showMessage(f"Modulando ({mtype}) — Carrier {carrier} Hz, Dev {fdev} Hz")
        except Exception as e:
            self.statusbar.showMessage(f"Erro ao iniciar stream: {e}")

    def start_demodulate_live(self):
        if self.worker and self.worker.running:
            self.statusbar.showMessage("Stream já em execução. Pare antes.")
            return
        dtype = self.dem_type_combo.currentText()
        self.worker = StreamWorker(mode='demodulate', mod_type=dtype, carrier=CARRIER_DEFAULT, f_dev=F_DEV_DEFAULT)
        try:
            self.worker.start()
            self.statusbar.showMessage(f"Demodulação ao vivo ({dtype}) iniciada")
        except Exception as e:
            self.statusbar.showMessage(f"Erro ao iniciar stream: {e}")

    def stop_stream(self):
        if self.worker:
            self.worker.stop()
            self.statusbar.showMessage("Stream parado.")
            self.worker = None
        else:
            self.statusbar.showMessage("Nenhum stream ativo.")

    def save_modulated(self):
        if not self.worker:
            self.statusbar.showMessage("Nenhum stream ativo para salvar.")
            return
        success = self.worker.save_buffer('modulated.wav')
        if success:
            self.statusbar.showMessage("Arquivo salvo: modulated.wav")
        else:
            self.statusbar.showMessage("Buffer vazio — nada para salvar.")

    def update_plot(self):
        if self.worker:
            data = self.worker.latest_out_block
            if data is not None and len(data) > 0:
                x = np.arange(len(data)) / FS
                self.plot_curve.setData(x, data)
        if self.last_demodulated is not None:
            arr = self.last_demodulated
            L = min(len(arr), 4096)
            x = np.arange(L) / FS
            self.dem_plot_curve.setData(x, arr[:L])

    def load_and_demodulate_file(self):
        fname, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Abrir WAV modulado", ".", "WAV files (*.wav)")
        if not fname:
            return
        try:
            fs_in, data = wav.read(fname)
            data = data.astype(np.float32)
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            dtype = self.dem_type_combo.currentText()
            if dtype == 'AM':
                dem = am_demod_block(data)
            else:
                analytic = hilbert(data)
                inst_phase = np.unwrap(np.angle(analytic))
                inst_freq = np.diff(inst_phase)
                inst_freq = np.append(inst_freq, inst_freq[-1])
                dem = inst_freq * (fs_in / (2.0 * np.pi * F_DEV_DEFAULT))
                dem = butter_lowpass(dem, cutoff=LP_CUTOFF, fs=fs_in)
            dem = dem / (np.max(np.abs(dem)) + 1e-9)
            wav.write("demodulated_from_file.wav", fs_in, dem.astype(np.float32))
            self.last_demodulated = dem
            self.statusbar.showMessage("Demodulado e salvo: demodulated_from_file.wav")
        except Exception as e:
            self.statusbar.showMessage(f"Erro ao processar arquivo: {e}")

    def save_last_demodulated(self):
        if self.last_demodulated is None:
            self.statusbar.showMessage("Nenhum sinal demodulado para salvar.")
            return
        wav.write("last_demodulated.wav", FS, (self.last_demodulated.astype(np.float32)))
        self.statusbar.showMessage("Salvo: last_demodulated.wav")


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
