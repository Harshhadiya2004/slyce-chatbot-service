'use client';

import { useState, useRef, useCallback, useEffect } from 'react';

// Web Speech API hook for browser-based speech recognition
// Supports Hindi, Gujarati, and English
export function useWebSpeechRecognition() {
  const [isListening, setIsListening] = useState(false);
  const [isSupported, setIsSupported] = useState(false);
  const recognitionRef = useRef(null);

  // Check support on mount
  useEffect(() => {
    if (typeof window !== 'undefined') {
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (SpeechRecognition) {
        setIsSupported(true);
        recognitionRef.current = new SpeechRecognition();
        recognitionRef.current.continuous = false;
        recognitionRef.current.interimResults = false;
        // Try Hindi first (better for Hindi/Gujarati), falls back to English
        recognitionRef.current.lang = 'hi-IN';
      }
    }
  }, []);

  const startListening = useCallback((onResult, onError) => {
    if (!recognitionRef.current) {
      onError?.('Speech recognition not supported');
      return;
    }

    // Try Hindi first, then Gujarati, then English
    const languages = ['hi-IN', 'gu-IN', 'en-IN'];
    let langIndex = 0;

    recognitionRef.current.lang = languages[langIndex];

    recognitionRef.current.onresult = (event) => {
      const transcript = event.results[0][0].transcript;
      console.log(`[Speech] Detected (${recognitionRef.current.lang}): ${transcript}`);
      onResult(transcript);
      setIsListening(false);
    };

    recognitionRef.current.onerror = (event) => {
      console.error('Speech recognition error:', event.error);
      if (event.error === 'language-not-supported' && langIndex < languages.length - 1) {
        // Try next language
        langIndex++;
        recognitionRef.current.lang = languages[langIndex];
        recognitionRef.current.start();
      } else {
        onError?.(event.error);
        setIsListening(false);
      }
    };

    recognitionRef.current.onend = () => {
      setIsListening(false);
    };

    recognitionRef.current.start();
    setIsListening(true);
  }, []);

  const stopListening = useCallback(() => {
    if (recognitionRef.current && isListening) {
      recognitionRef.current.stop();
      setIsListening(false);
    }
  }, [isListening]);

  return {
    isListening,
    isSupported,
    startListening,
    stopListening,
  };
}

// Audio recording hook (for backend processing with Sarvam AI)
export function useSpeechRecognition() {
  const [isRecording, setIsRecording] = useState(false);
  const [isSupported, setIsSupported] = useState(true);
  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);

  const startRecording = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          sampleRate: 44100
        }
      });

      // Prefer webm, fallback to wav
      let mimeType = 'audio/webm';
      if (!MediaRecorder.isTypeSupported('audio/webm')) {
        mimeType = 'audio/wav';
      }

      mediaRecorderRef.current = new MediaRecorder(stream, { mimeType });
      chunksRef.current = [];

      mediaRecorderRef.current.ondataavailable = (e) => {
        if (e.data.size > 0) {
          chunksRef.current.push(e.data);
          console.log(`[Audio] Chunk received: ${e.data.size} bytes`);
        }
      };

      // Request data every 100ms to ensure we get chunks
      mediaRecorderRef.current.start(100);
      setIsRecording(true);
      console.log(`[Audio] Recording started with ${mimeType}`);
    } catch (error) {
      console.error('Error starting recording:', error);
      setIsSupported(false);
    }
  }, []);

  const stopRecording = useCallback(() => {
    return new Promise((resolve) => {
      if (mediaRecorderRef.current && isRecording) {
        mediaRecorderRef.current.onstop = () => {
          const audioBlob = new Blob(chunksRef.current, {
            type: mediaRecorderRef.current.mimeType,
          });

          console.log(`[Audio] Recording stopped. Total size: ${audioBlob.size} bytes, chunks: ${chunksRef.current.length}`);

          const reader = new FileReader();
          reader.onloadend = () => {
            const base64 = reader.result.split(',')[1];
            const format = mediaRecorderRef.current.mimeType.includes('webm')
              ? 'webm'
              : 'wav';
            console.log(`[Audio] Base64 length: ${base64.length}, format: ${format}`);
            resolve({ base64, format });
          };
          reader.readAsDataURL(audioBlob);

          // Stop all audio tracks
          mediaRecorderRef.current.stream.getTracks().forEach((track) => track.stop());
        };

        mediaRecorderRef.current.stop();
        setIsRecording(false);
      } else {
        resolve(null);
      }
    });
  }, [isRecording]);

  const toggleRecording = useCallback(async () => {
    if (isRecording) {
      return await stopRecording();
    } else {
      await startRecording();
      return null;
    }
  }, [isRecording, startRecording, stopRecording]);

  return {
    isRecording,
    isSupported,
    startRecording,
    stopRecording,
    toggleRecording,
  };
}
