import streamlit as st
import numpy as np
import plotly.graph_objects as go
import io
import wave

from scipy.signal import butter, sosfiltfilt, spectrogram

from signal_processing import (
    generate_ppg_signal,
    apply_bandpass_filter
)

from heart_rate import calculate_heart_rate


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="PPG Heart Rate Monitor",
    page_icon="❤️",
    layout="wide"
)


# =====================================================
# 2. HEARTBEAT AUDIO GENERATION
# =====================================================

def generate_heartbeat_sound(bpm, duration=10):

    sample_rate = 44100

    if bpm <= 0:
        return None

    total_samples = int(sample_rate * duration)

    t = np.arange(total_samples) / sample_rate

    audio = np.zeros(total_samples, dtype=np.float64)

    beat_interval = 60.0 / bpm

    beat_times = np.arange(0.3, duration, beat_interval)

    for beat in beat_times:

        # First sound: LUB
        start = int(beat * sample_rate)

        length = int(0.14 * sample_rate)

        if start + length <= total_samples:

            x = np.arange(length) / sample_rate

            lub = (
                np.exp(-25 * x)
                * (
                    np.sin(2 * np.pi * 75 * x)
                    + 0.4 * np.sin(2 * np.pi * 120 * x)
                )
            )

            audio[start:start + length] += lub

        # Second sound: DUB
        dub_time = beat + 0.22

        start = int(dub_time * sample_rate)

        length = int(0.18 * sample_rate)

        if start + length <= total_samples:

            x = np.arange(length) / sample_rate

            dub = (
                np.exp(-20 * x)
                * (
                    np.sin(2 * np.pi * 55 * x)
                    + 0.4 * np.sin(2 * np.pi * 90 * x)
                )
            )

            audio[start:start + length] += 0.8 * dub

    # Normalize audio
    peak = np.max(np.abs(audio))

    if peak == 0:
        return None

    audio = audio / peak

    audio = audio * 0.9

    audio = (audio * 32767).astype(np.int16)

    # Create WAV file
    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav:

        wav.setnchannels(1)

        wav.setsampwidth(2)

        wav.setframerate(sample_rate)

        wav.writeframes(audio.tobytes())

    return buffer.getvalue()


# ==========================================
# ADD NOISE TO HEARTBEAT AUDIO
# ==========================================

def add_audio_noise(audio_bytes, noise_level=0.05):

    with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:

        params = wav_file.getparams()
        frames = wav_file.readframes(wav_file.getnframes())

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float64)

    noise = np.random.normal(
        0,
        noise_level * 32767,
        len(audio)
    )

    noisy_audio = audio + noise

    noisy_audio = np.clip(
        noisy_audio,
        -32768,
        32767
    ).astype(np.int16)

    output = io.BytesIO()

    with wave.open(output, "wb") as wav_file:

        wav_file.setparams(params)
        wav_file.writeframes(noisy_audio.tobytes())

    return output.getvalue()

# =====================================================
# 3. AUDIO SIGNAL PROCESSING
# =====================================================

def process_heartbeat_audio(audio_bytes):

    sample_rate = 44100

    # Read WAV audio
    with wave.open(io.BytesIO(audio_bytes), "rb") as wav:

        audio_data = wav.readframes(wav.getnframes())

    # Convert audio to NumPy array
    audio_signal = np.frombuffer(
        audio_data,
        dtype=np.int16
    ).astype(np.float64)

    audio_signal = audio_signal / 32767.0

    # Apply Bandpass Filter
    sos = butter(
        4,
        [20, 200],
        btype="bandpass",
        fs=sample_rate,
        output="sos"
    )

    filtered_audio = sosfiltfilt(
        sos,
        audio_signal
    )

    # FFT Analysis
    fft_values = np.fft.rfft(filtered_audio)

    frequencies = np.fft.rfftfreq(
        len(filtered_audio),
        d=1 / sample_rate
    )

    magnitude = np.abs(fft_values)

    return (
        audio_signal,
        filtered_audio,
        frequencies,
        magnitude,
        sample_rate
    )

# ==========================================
# REMOVE NOISE FROM HEARTBEAT AUDIO
# ==========================================

def remove_audio_noise(audio_bytes):

    with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:

        params = wav_file.getparams()
        frames = wav_file.readframes(wav_file.getnframes())

    sample_rate = params.framerate
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float64)

    # Normalize audio
    audio = audio / 32768.0

    # Butterworth Band-Pass Filter
    low_cutoff = 20
    high_cutoff = 200

    sos = butter(
        4,
        [low_cutoff, high_cutoff],
        btype="bandpass",
        fs=sample_rate,
        output="sos"
    )

    filtered_audio = sosfiltfilt(sos, audio)

    # Convert back to int16
    filtered_audio = np.clip(
        filtered_audio * 32767,
        -32768,
        32767
    ).astype(np.int16)

    output = io.BytesIO()

    with wave.open(output, "wb") as wav_file:
        wav_file.setparams(params)
        wav_file.writeframes(filtered_audio.tobytes())

    return output.getvalue()

# ==========================================
# AUDIO FFT ANALYSIS
# ==========================================

def calculate_audio_fft(audio_bytes):

    with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:

        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float64)

    # Normalize audio
    audio = audio / 32768.0

    # Apply FFT
    fft_values = np.fft.rfft(audio)
    frequencies = np.fft.rfftfreq(
        len(audio),
        d=1 / sample_rate
    )

    magnitude = np.abs(fft_values) / len(audio)

    return frequencies, magnitude

# ==========================================
# AUDIO TIME DOMAIN
# ==========================================

def get_audio_waveform(audio_bytes):

    with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:

        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())

    audio = np.frombuffer(
        frames,
        dtype=np.int16
    ).astype(np.float64)

    audio = audio / 32768.0

    time_axis = np.arange(len(audio)) / sample_rate

    return time_axis, audio

# ==========================================
# SIGNAL TO NOISE RATIO (SNR)
# ==========================================

def calculate_snr(original_audio, processed_audio):

    original_time, original_signal = get_audio_waveform(
        original_audio
    )

    processed_time, processed_signal = get_audio_waveform(
        processed_audio
    )

    min_length = min(
        len(original_signal),
        len(processed_signal)
    )

    original_signal = original_signal[:min_length]
    processed_signal = processed_signal[:min_length]

    noise = original_signal - processed_signal

    signal_power = np.mean(original_signal ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power == 0:
        return float("inf")

    if signal_power == 0:
        return 0

    snr = 10 * np.log10(signal_power / noise_power)

    return round(float(snr), 2)

# ==========================================
# AUDIO STATISTICS
# ==========================================

def calculate_audio_statistics(audio_bytes):

    time_axis, audio = get_audio_waveform(audio_bytes)

    duration = len(audio) / (
        len(audio) / time_axis[-1]
    ) if len(time_axis) > 1 else 0

    peak_amplitude = np.max(np.abs(audio))

    rms = np.sqrt(np.mean(audio ** 2))

    mean_amplitude = np.mean(audio)

    standard_deviation = np.std(audio)

    return {
        "Duration": round(float(duration), 2),
        "Peak Amplitude": round(float(peak_amplitude), 4),
        "RMS Amplitude": round(float(rms), 4),
        "Mean Amplitude": round(float(mean_amplitude), 4),
        "Standard Deviation": round(float(standard_deviation), 4)
    }

# ==========================================
# SPECTROGRAM ANALYSIS
# ==========================================

def calculate_spectrogram(audio_bytes):

    with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:

        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())

    audio = np.frombuffer(
        frames,
        dtype=np.int16
    ).astype(np.float64)

    audio = audio / 32768.0

    frequencies, times, power = spectrogram(
        audio,
        fs=sample_rate,
        nperseg=1024,
        noverlap=512
    )

    power_db = 10 * np.log10(power + 1e-12)

    return frequencies, times, power_db

# =====================================================
# 4. PPG SIGNAL PROCESSING
# =====================================================

def process_signal(duration, sampling_rate):

    # Generate PPG Signal
    t, original_signal, fs = generate_ppg_signal(
        duration=duration,
        sampling_rate=sampling_rate
    )

    # Apply Bandpass Filter
    filtered_signal = apply_bandpass_filter(
        original_signal,
        fs
    )

    # Detect Peaks and Calculate Heart Rate
    heart_rate, peaks = calculate_heart_rate(
        filtered_signal,
        fs
    )

    # FFT Analysis
    fft_values = np.fft.rfft(filtered_signal)

    frequencies = np.fft.rfftfreq(
        len(filtered_signal),
        d=1 / fs
    )

    magnitude = np.abs(fft_values)

    # Find Dominant Frequency
    valid_indices = np.where(
        (frequencies >= 0.5) &
        (frequencies <= 4.0)
    )[0]

    if len(valid_indices) > 0:

        dominant_index = valid_indices[
            np.argmax(magnitude[valid_indices])
        ]

        dominant_frequency = frequencies[dominant_index]

        fft_heart_rate = dominant_frequency * 60

    else:

        dominant_frequency = 0

        fft_heart_rate = 0

    return {
        "time": t,
        "original": original_signal,
        "filtered": filtered_signal,
        "peaks": peaks,
        "heart_rate": heart_rate,
        "frequencies": frequencies,
        "magnitude": magnitude,
        "dominant_frequency": dominant_frequency,
        "fft_heart_rate": fft_heart_rate,
        "sampling_rate": fs
    }


# =====================================================
# 5. DASHBOARD HEADER
# =====================================================

st.title("❤️ PPG Heart Rate Monitoring System")

st.markdown(
    """
    ### Digital Signal Processing Project

    This system demonstrates:

    - PPG Signal Generation
    - Noise Reduction
    - Digital Bandpass Filtering
    - Peak Detection
    - Heart Rate Estimation
    - Fast Fourier Transform (FFT)
    - Heartbeat Audio Generation
    - Audio Signal Processing
    """
)

st.divider()


# =====================================================
# 6. SIDEBAR SETTINGS
# =====================================================

st.sidebar.header("⚙️ Signal Settings")

duration = st.sidebar.slider(
    "Signal Duration (seconds)",
    min_value=10,
    max_value=60,
    value=15
)

sampling_rate = st.sidebar.selectbox(
    "Sampling Rate (Hz)",
    [100, 200, 250, 500],
    index=0
)

# ==========================================
# HEARTBEAT AUDIO SETTINGS
# ==========================================

st.sidebar.divider()

st.sidebar.header("🔊 Audio Settings")

audio_bpm = st.sidebar.slider(
    "Heartbeat Speed (BPM)",
    min_value=40,
    max_value=180,
    value=75,
    step=5
)

audio_duration = st.sidebar.slider(
    "Audio Duration (Seconds)",
    min_value=5,
    max_value=20,
    value=10
)

generate_audio_button = st.sidebar.button(
    "Generate Heartbeat Audio",
    use_container_width=True
)

analyze_button = st.sidebar.button(
    "Analyze Signal",
    use_container_width=True
)


# =====================================================
# 7. SESSION STATE
# =====================================================

if "results" not in st.session_state:

    st.session_state.results = None


if analyze_button or st.session_state.results is None:

    try:

        st.session_state.results = process_signal(
            duration,
            sampling_rate
        )

    except Exception as error:

        st.error(f"Processing Error: {error}")

        st.stop()


data = st.session_state.results


# =====================================================
# 8. HEART RATE RESULTS
# =====================================================

st.header("📊 Heart Rate Results")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Peak Detection BPM",
        f"{data['heart_rate']:.2f}"
    )

with col2:

    st.metric(
        "FFT Estimated BPM",
        f"{data['fft_heart_rate']:.2f}"
    )

with col3:

    st.metric(
        "Detected Peaks",
        len(data["peaks"])
    )

st.divider()


# =====================================================
# 9. HEARTBEAT AUDIO PLAYER
# =====================================================

st.header("🔊 Heartbeat Audio Generator")

st.write(
    "Generate heartbeat sounds using your selected BPM."
)

if (
    "custom_audio" not in st.session_state
    or generate_audio_button
):

    st.session_state.custom_audio = generate_heartbeat_sound(
        audio_bpm,
        duration=audio_duration
    )

    st.session_state.custom_bpm = audio_bpm

if st.session_state.custom_audio is not None:

    st.audio(
        st.session_state.custom_audio,
        format="audio/wav"
    )

    st.success(
        f"Heartbeat Speed: {st.session_state.custom_bpm} BPM"
    )

    st.download_button(
        label="⬇️ Download Heartbeat Audio",
        data=st.session_state.custom_audio,
        file_name="heartbeat_audio.wav",
        mime="audio/wav"
    )


# =====================================================
# 10. ORIGINAL PPG SIGNAL
# =====================================================

st.header("📈 Original PPG Signal")

fig1 = go.Figure()

fig1.add_trace(
    go.Scatter(
        x=data["time"],
        y=data["original"],
        mode="lines",
        name="Original PPG"
    )
)

fig1.update_layout(
    title="Original PPG Signal with Noise",
    xaxis_title="Time (seconds)",
    yaxis_title="Amplitude",
    template="plotly_white"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)


# =====================================================
# 11. FILTERED PPG SIGNAL AND PEAK DETECTION
# =====================================================

st.header("🧹 Filtered PPG Signal")

fig2 = go.Figure()

fig2.add_trace(
    go.Scatter(
        x=data["time"],
        y=data["filtered"],
        mode="lines",
        name="Filtered PPG"
    )
)

fig2.add_trace(
    go.Scatter(
        x=data["time"][data["peaks"]],
        y=data["filtered"][data["peaks"]],
        mode="markers",
        marker=dict(
            color="red",
            size=8
        ),
        name="Detected Peaks"
    )
)

fig2.update_layout(
    title="Filtered PPG Signal and Detected Peaks",
    xaxis_title="Time (seconds)",
    yaxis_title="Amplitude",
    template="plotly_white"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)


# =====================================================
# 12. PPG FFT ANALYSIS
# =====================================================

st.header("📡 PPG Frequency Domain Analysis")

fig3 = go.Figure()

fig3.add_trace(
    go.Scatter(
        x=data["frequencies"],
        y=data["magnitude"],
        mode="lines",
        name="PPG FFT"
    )
)

fig3.update_layout(
    title="PPG Frequency Spectrum",
    xaxis_title="Frequency (Hz)",
    yaxis_title="Magnitude",
    xaxis_range=[0, 5],
    template="plotly_white"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)


# =====================================================
# 13. HEARTBEAT AUDIO SIGNAL ANALYSIS
# =====================================================

st.divider()

st.header("🎵 Heartbeat Audio Signal Processing")

# =====================================================
# HEARTBEAT AUDIO PLAYER
# =====================================================

st.header("🔊 Heartbeat Audio Generator")

if (
    "custom_audio" not in st.session_state
    or generate_audio_button
):
    st.session_state.custom_audio = generate_heartbeat_sound(
        audio_bpm,
        duration=audio_duration
    )

    st.session_state.custom_bpm = audio_bpm

if st.session_state.custom_audio is not None:

    st.audio(
        st.session_state.custom_audio,
        format="audio/wav"
    )

    st.success(
        f"Heartbeat Speed: {st.session_state.custom_bpm} BPM"
    )

    st.download_button(
    label="⬇️ Download Heartbeat Audio",
    data=st.session_state.custom_audio,
    file_name="heartbeat_audio.wav",
    mime="audio/wav",
    key="heartbeat_audio_download"
)
    
# ==========================================
# NOISE ADDITION
# ==========================================

st.divider()

st.subheader("🎚️ Noise Addition")

noise_level = st.slider(
    "Noise Level",
    min_value=0.0,
    max_value=0.30,
    value=0.05,
    step=0.01
)

if st.button("Add Noise", key="add_noise_button"):

    st.session_state.noisy_audio = add_audio_noise(
        st.session_state.custom_audio,
        noise_level
    )

    st.success("Noise added successfully!")

if "noisy_audio" in st.session_state:

    st.write("### Original Audio")
    st.audio(
        st.session_state.custom_audio,
        format="audio/wav"
    )

    st.write("### Noisy Audio")
    st.audio(
        st.session_state.noisy_audio,
        format="audio/wav"
    )

    st.download_button(
        "Download Noisy Audio",
        data=st.session_state.noisy_audio,
        file_name="noisy_heartbeat.wav",
        mime="audio/wav",
        key="noisy_audio_download"
    )
    
# ==========================================
# NOISE REMOVAL
# ==========================================

st.divider()

st.subheader("🧹 Noise Removal")

if "noisy_audio" in st.session_state:

    if st.button("Remove Noise", key="remove_noise_button"):

        st.session_state.filtered_audio = remove_audio_noise(
            st.session_state.noisy_audio
        )

        st.success("Noise removal completed!")

    if "filtered_audio" in st.session_state:

        st.write("### Noisy Audio")
        st.audio(
            st.session_state.noisy_audio,
            format="audio/wav"
        )

        st.write("### Filtered Audio")
        st.audio(
            st.session_state.filtered_audio,
            format="audio/wav"
        )

        st.download_button(
            "Download Filtered Audio",
            data=st.session_state.filtered_audio,
            file_name="filtered_heartbeat.wav",
            mime="audio/wav",
            key="filtered_audio_download"
        )

else:
    st.info("Please generate noisy audio first.")
    
# ==========================================
# FFT COMPARISON
# ==========================================

st.divider()

st.header("📊 FFT Frequency Comparison")

if "noisy_audio" in st.session_state:

    original_freq, original_fft = calculate_audio_fft(
        st.session_state.custom_audio
    )

    noisy_freq, noisy_fft = calculate_audio_fft(
        st.session_state.noisy_audio
    )

    fig_fft = go.Figure()

    fig_fft.add_trace(go.Scatter(
        x=original_freq,
        y=original_fft,
        mode="lines",
        name="Original Audio"
    ))

    fig_fft.add_trace(go.Scatter(
        x=noisy_freq,
        y=noisy_fft,
        mode="lines",
        name="Noisy Audio"
    ))

    if "filtered_audio" in st.session_state:

        filtered_freq, filtered_fft = calculate_audio_fft(
            st.session_state.filtered_audio
        )

        fig_fft.add_trace(go.Scatter(
            x=filtered_freq,
            y=filtered_fft,
            mode="lines",
            name="Filtered Audio"
        ))

    fig_fft.update_layout(
        title="FFT Comparison Before and After Noise Removal",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Magnitude",
        template="plotly_dark",
        height=500
    )

    st.plotly_chart(
        fig_fft,
        use_container_width=True
    )

    st.caption(
        "FFT shows the frequency components of each audio signal."
    )

else:

    st.info("Generate noisy audio to view FFT comparison.")

# ==========================================
# TIME DOMAIN COMPARISON
# ==========================================

st.divider()

st.header("📈 Time Domain Comparison")

if "noisy_audio" in st.session_state:

    original_time, original_signal = get_audio_waveform(
        st.session_state.custom_audio
    )

    noisy_time, noisy_signal = get_audio_waveform(
        st.session_state.noisy_audio
    )

    fig_time = go.Figure()

    fig_time.add_trace(go.Scatter(
        x=original_time,
        y=original_signal,
        mode="lines",
        name="Original Audio"
    ))

    fig_time.add_trace(go.Scatter(
        x=noisy_time,
        y=noisy_signal,
        mode="lines",
        name="Noisy Audio"
    ))

    if "filtered_audio" in st.session_state:

        filtered_time, filtered_signal = get_audio_waveform(
            st.session_state.filtered_audio
        )

        fig_time.add_trace(go.Scatter(
            x=filtered_time,
            y=filtered_signal,
            mode="lines",
            name="Filtered Audio"
        ))

    fig_time.update_layout(
        title="Heartbeat Audio - Time Domain Analysis",
        xaxis_title="Time (Seconds)",
        yaxis_title="Amplitude",
        template="plotly_dark",
        height=500
    )

    st.plotly_chart(
        fig_time,
        use_container_width=True
    )

else:

    st.info("Generate noisy audio to view Time Domain Comparison.")

# ==========================================
# SNR ANALYSIS
# ==========================================

st.divider()

st.header("📊 Signal Quality Analysis (SNR)")

if "noisy_audio" in st.session_state:

    original_audio = st.session_state.custom_audio
    noisy_audio = st.session_state.noisy_audio

    noisy_snr = calculate_snr(
        original_audio,
        noisy_audio
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "SNR Before Filtering",
            f"{noisy_snr} dB"
        )

    if "filtered_audio" in st.session_state:

        filtered_snr = calculate_snr(
            original_audio,
            st.session_state.filtered_audio
        )

        with col2:
            st.metric(
                "SNR After Filtering",
                f"{filtered_snr} dB",
                delta=f"{filtered_snr - noisy_snr:.2f} dB"
            )

        if filtered_snr > noisy_snr:
            st.success(
                "The filtering process improved the signal quality."
            )
        else:
            st.warning(
                "The filtering process did not improve the measured SNR."
            )

    else:
        st.info("Remove noise first to calculate SNR after filtering.")

else:
    st.info("Generate noisy audio first to calculate SNR.")

# ==========================================
# AUDIO STATISTICS DASHBOARD
# ==========================================

st.divider()

st.header("📋 Audio Statistics Dashboard")

if "custom_audio" in st.session_state:

    original_stats = calculate_audio_statistics(
        st.session_state.custom_audio
    )

    st.subheader("Original Audio")

    cols = st.columns(3)

    for index, (name, value) in enumerate(original_stats.items()):

        with cols[index % 3]:
            st.metric(name, value)

    if "noisy_audio" in st.session_state:

        noisy_stats = calculate_audio_statistics(
            st.session_state.noisy_audio
        )

        st.subheader("Noisy Audio")

        cols = st.columns(3)

        for index, (name, value) in enumerate(noisy_stats.items()):

            with cols[index % 3]:
                st.metric(name, value)

    if "filtered_audio" in st.session_state:

        filtered_stats = calculate_audio_statistics(
            st.session_state.filtered_audio
        )

        st.subheader("Filtered Audio")

        cols = st.columns(3)

        for index, (name, value) in enumerate(filtered_stats.items()):

            with cols[index % 3]:
                st.metric(name, value)

else:

    st.info("Generate heartbeat audio to view statistics.")

# ==========================================
# SPECTROGRAM COMPARISON
# ==========================================

st.divider()

st.header("🌈 Spectrogram Analysis")

if "custom_audio" in st.session_state:

    audio_options = {
        "Original Audio": st.session_state.custom_audio
    }

    if "noisy_audio" in st.session_state:
        audio_options["Noisy Audio"] = st.session_state.noisy_audio

    if "filtered_audio" in st.session_state:
        audio_options["Filtered Audio"] = st.session_state.filtered_audio

    selected_audio = st.selectbox(
        "Select Audio Signal",
        list(audio_options.keys()),
        key="spectrogram_audio_selection"
    )

    frequencies, times, power_db = calculate_spectrogram(
        audio_options[selected_audio]
    )

    fig_spectrogram = go.Figure(
        data=go.Heatmap(
            x=times,
            y=frequencies,
            z=power_db,
            colorscale="Viridis",
            colorbar=dict(title="Power (dB)")
        )
    )

    fig_spectrogram.update_layout(
        title=f"{selected_audio} - Spectrogram",
        xaxis_title="Time (Seconds)",
        yaxis_title="Frequency (Hz)",
        template="plotly_dark",
        height=550
    )

    st.plotly_chart(
        fig_spectrogram,
        use_container_width=True
    )

    st.caption(
        "The Spectrogram shows how the frequency content changes over time."
    )

else:

    st.info("Generate heartbeat audio to view its Spectrogram.")

# ==========================================
# PROJECT OVERVIEW
# ==========================================

st.divider()

st.header("📚 Project Overview")

st.markdown("""
### 🔊 Heartbeat Audio Processing System

This project demonstrates digital signal processing
techniques applied to a simulated heartbeat audio signal.

### 🎯 Project Objectives

- Generate simulated heartbeat audio.
- Control heartbeat speed using BPM.
- Add artificial noise to the audio.
- Remove noise using a Butterworth Band-Pass Filter.
- Analyze audio signals in the Time Domain.
- Analyze frequency components using FFT.
- Visualize frequency changes using Spectrogram.
- Evaluate signal quality using SNR.

### ⚙️ DSP Techniques Used

| Technique | Purpose |
|---|---|
| Noise Addition | Simulate noisy audio |
| Band-Pass Filter | Reduce unwanted frequencies |
| FFT | Frequency Domain Analysis |
| Time Domain | Visualize amplitude over time |
| Spectrogram | Time-Frequency Analysis |
| SNR | Evaluate signal quality |

### 🛠️ Technologies Used

- Python
- NumPy
- SciPy
- Streamlit
- Plotly
- Wave

### ⚠️ Project Limitation

The heartbeat audio is synthetically generated
for educational DSP demonstration.

It is not a real medical recording or a diagnostic system.
""")
