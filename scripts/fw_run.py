import ctranslate2
import transformers
import librosa
from faster_whisper import WhisperModel

# Путь к сконвертированной модели
model_path = "/home/egor.nidental/tasks/arabic_train/train_results/najdi_small_ver_1_ct2"
# model_path = "/home/egor.nidental/repositories/stt_tts/whisperhost/models/medium_230330"
model_path = "/home/egor.nidental/tasks/arabic_train/train_results/najdi_small_ver_1_freezed_encoder_ct2"

# Путь к вашему аудиофайлу (замените на свой)
audio_path = "/home/egor.nidental/tasks/gpu_service/first_callhome_sample.wav"

model = WhisperModel(
    model_path,
    device="cuda",
    device_index=3,
    compute_type="float16",
    cpu_threads=8)

# prompt = "Ålesund, Båtsfjord, Berlevåg, Bodø, Brønnøysund, Finnsnes, Florø, Hammerfest, Harstad, Havøysund, Honningsvåg, Kjøllefjord, Kristiansund, Måløy, Mehamn, Molde, Nesna, Øksfjord, Ørnes, Risøyhamn, Rørvik, Sandnessjøen, Skjervøy, Sortland, Stamsund, Stokmarknes, Svolvær, Torvik, Vadsø, Vardø, Fram, FridjofNansen, KongHarald, Maud, Midnatsol, Nordkapp, Nordlys, Nordnorge, Nordstjernen, OttoSvedrup, Polarlys, RichardWith, RoaldAmundsen, SantaCruzII, Spitsbergen, Trollfjord, Vesteralen, Hurtigruten"
prompt = ""
# hotwords = "Ålesund, Båtsfjord, Berlevåg, Bodø, Brønnøysund, Finnsnes, Florø, Hammerfest, Harstad, Havøysund, Honningsvåg, Kjøllefjord, Kristiansund, Måløy, Mehamn, Molde, Nesna, Øksfjord, Ørnes, Risøyhamn, Rørvik, Sandnessjøen, Skjervøy, Sortland, Stamsund, Stokmarknes, Svolvær, Torvik, Vadsø, Vardø, Fram, FridjofNansen, KongHarald, Maud, Midnatsol, Nordkapp, Nordlys, Nordnorge, Nordstjernen, OttoSvedrup"

# NOT BATCHED
segments, info = model.transcribe(
    audio_path,
    initial_prompt=prompt,
    # hotwords=hotwords,
    vad_filter=True,
    word_timestamps=True,
    without_timestamps=True,
    condition_on_previous_text=False,)

for s in segments:
    print(s.text.strip())

print(info)