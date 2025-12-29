import AuthAudio from '../src/index.js';

async function main() {
    console.log('🎙️  AuthAudio - Audio Authentication Demo\n');
    console.log('='.repeat(50));

    try {
        // Create classifier instance
        console.log('\n📦 Creating AuthAudio classifier...');
        const classifier = new AuthAudio();

        // Load model
        console.log('📥 Loading model...');
        await classifier.loadModel();
        console.log('✓ Model loaded successfully!\n');

        // Example: Predict from pre-extracted features
        console.log('Example: Predicting from pre-extracted MFCC features');
        console.log('-'.repeat(50));

        // Simulate MFCC features (40 coefficients)
        // In production, extract these using Python librosa:
        // import librosa, numpy as np
        // audio, sr = librosa.load('file.wav')
        // mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        // features = np.mean(mfcc.T, axis=0)

        const mockFeatures = new Float32Array(40).map(() => Math.random() * 2 - 1);
        console.log('Using mock MFCC features (40 coefficients)');
        console.log('Note: In production, extract features using Python librosa\n');

        const result = await classifier.predictFromFeatures(mockFeatures);

        console.log('📊 Results:');
        console.log(`  Prediction: ${result.prediction}`);
        console.log(`  Confidence: ${result.confidence}`);
        console.log(`  Probabilities:`);
        console.log(`    - Human: ${result.probabilities.human}`);
        console.log(`    - AI-Generated: ${result.probabilities.ai}`);

        console.log('\n' + '='.repeat(50));
        console.log('✓ Demo completed successfully!');
        console.log('\n💡 To use with real audio:');
        console.log('   1. Extract features using Python librosa (see README.md)');
        console.log('   2. Pass the 40 MFCC coefficients to predictFromFeatures()');

    } catch (error) {
        console.error('\n❌ Error:', error.message);
        console.error(error.stack);
        process.exit(1);
    }
}

main();
