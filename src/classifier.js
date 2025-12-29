import * as tf from '@tensorflow/tfjs-node';
import { fileURLToPath } from 'url';
import { dirname, join } from 'path';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

/**
 * AuthAudio - AI-powered audio authentication classifier
 * Detects whether audio is fake (AI-generated) or real (human)
 */
export class AuthAudio {
  constructor() {
    this.model = null;
    this.isLoaded = false;
  }

  /**
   * Load the TensorFlow.js model
   * @returns {Promise<void>}
   */
  async loadModel() {
    if (this.isLoaded) {
      return;
    }

    try {
      const modelPath = join(__dirname, '../model/audio_classifier.h5');
      // Load .h5 model directly using TensorFlow.js Node
      this.model = await tf.loadLayersModel(`file://${modelPath}`);
      this.isLoaded = true;
      console.log('✓ AuthAudio model loaded successfully');
    } catch (error) {
      throw new Error(`Failed to load model: ${error.message}`);
    }
  }

  /**
   * Predict from pre-extracted MFCC features
   * 
   * Features should be extracted using Python librosa:
   * ```python
   * import librosa
   * import numpy as np
   * 
   * audio, sr = librosa.load(file_path)
   * mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
   * features = np.mean(mfcc.T, axis=0)  # 40 coefficients
   * ```
   * 
   * @param {Array<number>|Float32Array} features - 40 MFCC coefficients
   * @returns {Promise<Object>} - Prediction results
   */
  async predictFromFeatures(features) {
    if (!this.isLoaded) {
      await this.loadModel();
    }

    if (features.length !== 40) {
      throw new Error('Features must be an array of 40 MFCC coefficients');
    }

    try {
      // Prepare input tensor (shape: [1, 40])
      const inputTensor = tf.tensor2d([Array.from(features)], [1, 40]);

      // Make prediction
      const prediction = this.model.predict(inputTensor);
      const probabilities = await prediction.data();

      // Clean up tensors
      inputTensor.dispose();
      prediction.dispose();

      // Parse results (index 0: human, index 1: AI-generated)
      const humanProb = probabilities[0];
      const aiProb = probabilities[1];

      const result = humanProb > aiProb ? 'Human' : 'AI-Generated';
      const confidence = Math.max(humanProb, aiProb) * 100;

      return {
        prediction: result,
        confidence: `${confidence.toFixed(2)}%`,
        probabilities: {
          human: `${(humanProb * 100).toFixed(2)}%`,
          ai: `${(aiProb * 100).toFixed(2)}%`
        },
        raw: {
          human: humanProb,
          ai: aiProb
        }
      };
    } catch (error) {
      throw new Error(`Prediction failed: ${error.message}`);
    }
  }
}

export default AuthAudio;
