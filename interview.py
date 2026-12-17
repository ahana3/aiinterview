import cv2
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wavfile
import whisper
import torch
from sentence_transformers import SentenceTransformer, util
import os
import subprocess
from deepface import DeepFace
import librosa
import pyttsx3
import json 


QUESTIONS_FILE = "questions.json" 
AUDIO_DURATION = 10
WHISPER_MODEL_NAME = "base"
SENTENCE_MODEL_NAME = 'all-MiniLM-L6-v2'
AUDIO_FS = 16000
BASE_DIR = r"C:\Users\sayan\OneDrive\Desktop\Project\AI Interview"
DATA_DIR = os.path.join(BASE_DIR, "data")
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
EYE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_eye.xml'
FFMPEG_PATH = r"C:\Program Files\ffmpeg-7.1.1-essentials_build\bin"


SCORE_WEIGHTS = {
    "similarity": 0.5,
    "eye_contact": 0.25,
    "emotion": 0.25
}


os.environ["PATH"] += os.pathsep + FFMPEG_PATH

# Check FFmpeg
def check_ffmpeg():
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        print("FFmpeg is available:", result.stdout.decode().split('\n')[0])
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: FFmpeg not found. Ensure FFmpeg 7.1.1 is installed at: C:\\Program Files\\ffmpeg-7.1.1-essentials_build\\bin")
        print("Download from: https://www.gyan.dev/ffmpeg/builds/")
        print("Add C:\\Program Files\\ffmpeg-7.1.1-essentials_build\\bin to system PATH.")
        return False


def load_models():
    if not check_ffmpeg():
        print("Cannot load Whisper without FFmpeg. Exiting.")
        return None, None
    print("Loading Whisper and SentenceTransformer models...")
    try:
        whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
        sentence_model = SentenceTransformer(SENTENCE_MODEL_NAME)
        return whisper_model, sentence_model
    except Exception as e:
        print(f"Error loading models: {e}")
        return None, None

whisper_model, sentence_model = load_models()
if whisper_model is None or sentence_model is None:
    print("Failed to load models. Exiting.")
    exit(1)


def load_questions():
    try:
        with open(QUESTIONS_FILE, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: {QUESTIONS_FILE} not found. Please create the file with questions.")
        exit(1)
    except json.JSONDecodeError:
        print(f"Error: Could not parse {QUESTIONS_FILE}. Check for JSON formatting errors.")
        exit(1)

QUESTIONS = load_questions()


face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
eye_cascade = cv2.CascadeClassifier(EYE_CASCADE_PATH)
if face_cascade.empty() or eye_cascade.empty():
    print("Error: Failed to load Haar cascades for face/eye detection.")
    exit(1)


def speak(text):
    """Converts text to speech and plays it."""
    try:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"Text-to-speech failed: {e}")

def create_user_folder(user_name):
    user_folder = os.path.join(DATA_DIR, f"user_{user_name.replace(' ', '_')}")
    if not os.path.exists(user_folder):
        os.makedirs(user_folder)
    return user_folder

def record_audio_and_analyze_face(user_folder, question_index):
    print(f"Recording audio for {AUDIO_DURATION} seconds and analyzing face...")
    video = cv2.VideoCapture(0)
    if not video.isOpened():
        print("Error: Could not open webcam for face analysis during recording.")
        return None, None, None
    
    recording = sd.rec(int(AUDIO_DURATION * AUDIO_FS), samplerate=AUDIO_FS, channels=1)
    emotions = []
    eye_contacts = []
    frames_analyzed = 0
    start_time = cv2.getTickCount()
    
    while (cv2.getTickCount() - start_time) / cv2.getTickFrequency() < AUDIO_DURATION:
        ret, frame = video.read()
        if not ret:
            print("Error: Failed to capture frame during recording.")
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        has_face = len(faces) > 0
        
        if has_face:
            (x, y, w, h) = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            temp_face_path = os.path.join(user_folder, "temp_face.jpg")
            cv2.imwrite(temp_face_path, face_roi)
            try:
                emotion_result = DeepFace.analyze(img_path=temp_face_path, actions=['emotion'], enforce_detection=False)
                dominant_emotion = emotion_result[0]['dominant_emotion'] if emotion_result else "unknown"
                emotions.append(dominant_emotion)
            except Exception as e:
                print(f"Emotion analysis failed: {e}")
                emotions.append("unknown")
            finally:
                if os.path.exists(temp_face_path):
                    os.remove(temp_face_path)
            
            eyes = eye_cascade.detectMultiScale(gray[y:y+h, x:x+w])
            has_eye_contact = len(eyes) >= 2
            eye_contacts.append(has_eye_contact)
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(frame, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0, 255, 0), 2)
            
            frames_analyzed += 1
        else:
            emotions.append("no_face")
            eye_contacts.append(False)
        
        cv2.imshow("Face Detection, Emotion, & Eye Contact Analysis", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    sd.wait()
    video.release()
    cv2.destroyAllWindows()
    
    audio_file = os.path.join(user_folder, f"response_q{question_index}.wav")
    try:
        wavfile.write(audio_file, AUDIO_FS, recording)
        if not os.path.exists(audio_file):
            print(f"Error: Failed to save {audio_file}.")
            return None, None, None
        print("Audio recorded and saved:", audio_file)
    except Exception as e:
        print(f"Error saving audio: {e}")
        return None, None, None
    
    
    eye_contact_percentage = (sum(eye_contacts) / len(eye_contacts) * 100) if eye_contacts else 0
    filtered_emotions = [e for e in emotions if e != "no_face"]
    dominant_emotion = max(set(filtered_emotions), key=filtered_emotions.count) if filtered_emotions else "unknown"
    
    return audio_file, dominant_emotion, eye_contact_percentage

def transcribe_audio(audio_file):
    if not check_ffmpeg():
        print("Cannot transcribe without FFmpeg. Exiting.")
        return "", []
    if audio_file is None or not os.path.exists(audio_file):
        print(f"Error: Audio file {audio_file} not found.")
        return "", []
    print("Transcribing audio...")
    try:
        result = whisper_model.transcribe(audio_file, fp16=False)
        transcript = result["text"].strip()
        segments = result["segments"]
        print("Audio transcribed.")
        return transcript, segments
    except Exception as e:
        print(f"Error transcribing audio: {e}")
        return "", []

def analyze_speech(transcript, segments, audio_file):
    try:
        y, sr = librosa.load(audio_file, sr=None)
    except Exception as e:
        print(f"Error loading audio with Librosa: {e}")
        return 0, 0, 0, 0, 0, 0, 0, None, []
    
    # Filler words (expanded)
    filler_words = ['um', 'uh', 'like', 'you know', 'so', 'basically', 'actually', 'er', 'ah', 'well']
    filler_count = sum(transcript.lower().count(filler) for filler in filler_words)
    
    # Speech speed (words per second)
    if segments:
        total_duration = segments[-1]['end'] - segments[0]['start']
        word_count = len(transcript.split())
        speech_speed = word_count / total_duration if total_duration > 0 else 0
    else:
        speech_speed = 0
    
 
    pauses, pause_durations = 0, []
    try:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
        for i in range(1, len(onsets)):
            pause = (onsets[i] - onsets[i-1]) / sr
            if pause > 0.5:
                pauses += 1
                pause_durations.append(pause)
    except Exception as e:
        print(f"Error in Librosa onset detection: {e}")
    
    # Pitch and volume
    mean_pitch, pitch_variation, mean_volume, volume_variation, tempo = 0, 0, 0, 0, 0
    try:
        pitch = librosa.yin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        if np.any(pitch > 0):
            mean_pitch = np.mean(pitch[pitch > 0])
            pitch_variation = np.std(pitch[pitch > 0])
        rms = librosa.feature.rms(y=y)[0]
        if len(rms) > 0:
            mean_volume = np.mean(rms)
            volume_variation = np.std(rms)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo = float(tempo[0]) if isinstance(tempo, np.ndarray) and tempo.size > 0 else float(tempo) if tempo else 0
    except Exception as e:
        print(f"Error in Librosa analysis: {e}")
    
    return filler_count, speech_speed, pauses, mean_pitch, pitch_variation, mean_volume, volume_variation, tempo, pause_durations

def score_response(transcript, expected_answers, dominant_emotion, eye_contact_percentage):
    if not transcript:
        return 0.0, 0.0, 0.0
    

    embedding_candidate = sentence_model.encode(transcript)
    max_similarity = 0.0
    for answer in expected_answers:
        embedding_expected = sentence_model.encode(answer)
        similarity = util.cos_sim(embedding_expected, embedding_candidate).item()
        if similarity > max_similarity:
            max_similarity = similarity
            
    # Emotion score
    if dominant_emotion in ['happy', 'neutral']:
        emotion_score = 1.0
    elif dominant_emotion in ['surprise']:
        emotion_score = 0.7
    elif dominant_emotion in ['sad']:
        emotion_score = 0.5
    else:
        emotion_score = 0.3
    
    # Overall score
    overall_score = (
        SCORE_WEIGHTS["similarity"] * max_similarity +
        SCORE_WEIGHTS["eye_contact"] * (eye_contact_percentage / 100) +
        SCORE_WEIGHTS["emotion"] * emotion_score
    )
    return max_similarity, overall_score, emotion_score

def get_feedback(similarity, filler_count, speech_speed, pauses, transcript_length, pitch_variation, volume_variation, tempo):
    feedback = []
    if transcript_length < 30:
        feedback.append("Too short - provide more detail with examples.")
    elif transcript_length > 150:
        feedback.append("Good detail - well elaborated.")
    else:
        feedback.append("Adequate length, but consider adding specific examples.")
    
    if filler_count > 3:
        feedback.append(f"Too many filler words ({filler_count}) - reduce 'um', 'uh', etc.")
    
    if speech_speed > 2.5:
        feedback.append("Speaking too fast - slow down for clarity.")
    elif speech_speed < 1.2:
        feedback.append("Speaking too slow - increase pace for engagement.")
    else:
        feedback.append("Good speech speed - clear and engaging.")
    
    if pauses > 2:
        feedback.append(f"Too many pauses ({pauses}) - practice for smoother delivery.")
    
    if pitch_variation > 100:
        feedback.append("High pitch variation - may indicate nervousness; aim for steadier tone.")
    elif pitch_variation < 20 and pitch_variation > 0:
        feedback.append("Low pitch variation - add more intonation for engagement.")
    
    if volume_variation < 0.05 and volume_variation > 0:
        feedback.append("Monotone volume - vary volume for more engagement.")
    
    if tempo > 150:
        feedback.append("High tempo - speech rhythm is fast; consider pacing.")
    elif tempo < 100 and tempo > 0:
        feedback.append("Low tempo - speech rhythm is slow; add energy.")
    
    if similarity < 0.5:
        feedback.append("More confidence needed - align answer closer to expected response.")
    
    return feedback

# --- Main Execution ---
def main():
    print("Starting AI Interview Prototype (CLI)")
    
    user_name = input("Enter your name: ").strip()
    if not user_name:
        print("Error: User name is required.")
        return
    
    user_folder = create_user_folder(user_name)
    output_file_path = os.path.join(user_folder, "interview_data_final.txt")
    
    with open(output_file_path, "w") as f:
        f.write(f"--- AI Interview Data for {user_name} ---\n\n")
    
    overall_scores = []
    num_questions = len(QUESTIONS)
    
    for i, q in enumerate(QUESTIONS, 1):
        question_text = f"Question {i}: {q['question']}"
        print(f"\n--- {question_text} ---")
        speak(q['question'])  # Make the question audible
        input("Press Enter to start recording your response...")
        
        audio_file, dominant_emotion, eye_contact_percentage = record_audio_and_analyze_face(user_folder, i)
        transcript, segments = transcribe_audio(audio_file)
        
        filler_count, speech_speed, pauses, mean_pitch, pitch_variation, mean_volume, volume_variation, tempo, pause_durations = analyze_speech(transcript, segments, audio_file)
        transcript_length = len(transcript.split())
        similarity, overall_score, emotion_score = score_response(transcript, q["expected_answers"], dominant_emotion, eye_contact_percentage)
        overall_scores.append(overall_score)
        feedback = get_feedback(similarity, filler_count, speech_speed, pauses, transcript_length, pitch_variation, volume_variation, tempo)
        
        # Display data in terminal
        print(f"\nTranscript:\n{transcript}")
        print("\nInterview Stats:")
        print(f"Dominant emotion: {dominant_emotion}")
        print(f"Eye contact percentage: {eye_contact_percentage:.2f}%")
        print(f"Filler words: {filler_count}")
        print(f"Speech speed: {speech_speed:.2f} words/sec")
        print(f"Pauses: {pauses} (average duration: {np.mean(pause_durations):.2f}s)" if pause_durations else "Pauses: 0")
        print(f"Mean pitch: {mean_pitch:.2f} Hz (variation: {pitch_variation:.2f})")
        print(f"Mean volume (RMS): {mean_volume:.2f} (variation: {volume_variation:.2f})")
        print(f"Tempo (BPM): {tempo:.2f}")
        print("\nScoring:")
        print(f"Semantic Similarity Score: {similarity:.2f} (out of 1.0)")
        print(f"Overall Score: {overall_score:.2f} (out of 1.0)")
        print("\nFeedback:")
        for fb in feedback:
            print(f"- {fb}")
        print("\n" + "="*50 + "\n")

        # Write data to file
        with open(output_file_path, "a") as f:
            f.write(f"--- {question_text} ---\n")
            f.write(f"\nTranscript:\n{transcript}\n")
            f.write(f"\nInterview Stats:\n")
            f.write(f"Dominant emotion: {dominant_emotion}\n")
            f.write(f"Eye contact percentage: {eye_contact_percentage:.2f}%\n")
            f.write(f"Filler words: {filler_count}\n")
            f.write(f"Speech speed: {speech_speed:.2f} words/sec\n")
            f.write(f"Pauses: {pauses} (average duration: {np.mean(pause_durations):.2f}s)\n" if pause_durations else "Pauses: 0\n")
            f.write(f"Mean pitch: {mean_pitch:.2f} Hz (variation: {pitch_variation:.2f})\n")
            f.write(f"Mean volume (RMS): {mean_volume:.2f} (variation: {volume_variation:.2f})\n")
            f.write(f"Tempo (BPM): {tempo:.2f}\n")
            f.write(f"\nScoring:\n")
            f.write(f"Semantic Similarity Score: {similarity:.2f} (out of 1.0)\n")
            f.write(f"Overall Score: {overall_score:.2f} (out of 1.0)\n")
            f.write("\nFeedback:\n")
            for fb in feedback:
                f.write(f"- {fb}\n")
            f.write("\n" + "="*50 + "\n\n")

    # Display final summary in terminal and write to file
    avg_overall_score = sum(overall_scores) / len(overall_scores) if overall_scores else 0
    print(f"\n--- Final Results ---")
    print(f"Final Overall Score: {avg_overall_score:.2f} (out of 1.0)")
    print(f"Based on {num_questions} question(s)")

    with open(output_file_path, "a") as f:
        f.write(f"--- Final Results ---\n")
        f.write(f"Final Overall Score: {avg_overall_score:.2f} (out of 1.0)\n")
        f.write(f"Based on {num_questions} question(s)\n")
        
    print("\nAll interview data saved to:", output_file_path)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram terminated by user.")
    finally:
        cv2.destroyAllWindows()