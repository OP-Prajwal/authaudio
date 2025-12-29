"""
Extract MFCC features from audio files for use with AuthAudio npm package.

Usage:
    python extract_features.py audio.wav
    python extract_features.py audio.wav --output features.json
"""

import sys
import json
import librosa
import numpy as np

def extract_features(audio_path):
    """
    Extract 40 MFCC features from audio file.
    Matches the training pipeline: librosa.feature.mfcc with mean aggregation.
    """
    # Load audio
    audio, sr = librosa.load(audio_path)
    
    # Extract 40 MFCC coefficients
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    
    # Calculate mean across time frames
    features = np.mean(mfcc.T, axis=0)
    
    return features.tolist()

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python extract_features.py <audio_file> [--output <output_file>]")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    output_file = None
    
    # Check for output flag
    if '--output' in sys.argv:
        output_index = sys.argv.index('--output')
        if len(sys.argv) > output_index + 1:
            output_file = sys.argv[output_index + 1]
    
    print(f"Extracting features from: {audio_path}")
    features = extract_features(audio_path)
    
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(features, f)
        print(f"✓ Features saved to: {output_file}")
    else:
        print(f"✓ Features (40 coefficients):")
        print(json.dumps(features, indent=2))
