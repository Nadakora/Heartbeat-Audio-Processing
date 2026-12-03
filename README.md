# Heartbeat Audio Processing System

## 1. Project Description

The Heartbeat Audio Processing System is a Digital Signal Processing (DSP) project developed using Python.

The system generates a simulated heartbeat audio signal and demonstrates how different DSP techniques can be applied to analyze and improve audio quality.

Users can control the heartbeat speed, add artificial noise, apply noise reduction, and compare the audio signals before and after processing.

**Note:** The heartbeat sound is synthetically generated for educational purposes. It is not a real medical recording.

## 2. Project Objectives

- Generate a simulated heartbeat audio signal.
- Control heartbeat speed using BPM (Beats Per Minute).
- Add artificial noise to the generated audio.
- Reduce noise using digital filtering.
- Compare original, noisy, and filtered audio.
- Analyze audio signals in the Time Domain.
- Analyze frequency components using FFT.
- Visualize audio frequencies using a Spectrogram.
- Evaluate signal quality using SNR.

## 3. Digital Signal Processing Techniques

| Technique | Description |
|---|---|
| Noise Addition | Adds artificial noise to the audio signal. |
| Band-Pass Filtering | Reduces unwanted frequency components. |
| FFT | Converts the signal from the Time Domain to the Frequency Domain. |
| Time Domain Analysis | Displays amplitude changes over time. |
| Spectrogram | Displays frequency content over time. |
| SNR | Provides an estimate of signal quality. |

## 4. Technologies Used

- Python
- NumPy
- SciPy
- Streamlit
- Plotly
- Wave
- Matplotlib

## 5. Project Structure

```text
Heartbeat_Audio_Processing/
│
├── app.py
├── signal_processing.py
├── heart_rate.py
├── requirements.txt
├── README.md
│
├── data/
│
└── venv/
```

## 6. Installation

Install the required Python libraries:

```bash
pip install numpy pandas scipy matplotlib plotly streamlit
```

## 7. How to Run the Project

Open the project folder in VS Code.

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## 8. System Workflow

1. Generate a simulated heartbeat audio signal.
2. Select the heartbeat speed (BPM).
3. Select the audio duration.
4. Generate the heartbeat sound.
5. Add artificial noise.
6. Apply the digital filter.
7. Compare the original, noisy, and filtered signals.
8. Analyze the signals using FFT and Spectrogram.
9. Evaluate signal quality using SNR.

## 9. Project Limitation

This project uses a synthetically generated heartbeat-like sound.

It does not use a microphone, record real heart sounds, or provide medical diagnosis.

The filtering and analysis results are intended for educational DSP demonstration only.

## 10. Conclusion

This project demonstrates practical applications of Digital Signal Processing in audio processing.

It provides an interactive environment for understanding noise addition, digital filtering, frequency analysis, time-frequency visualization, and signal quality evaluation.