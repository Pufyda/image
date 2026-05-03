'use client';

import { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import ImageComparison from '@/components/ImageComparison';

interface ProcessingResult {
  original: string;
  enhanced: string;
  processing_time_ms: number;
  filename: string;
}

export default function Home() {
  const [isProcessing, setIsProcessing] = useState(false);
  const [result, setResult] = useState<ProcessingResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const onDrop = useCallback(async (acceptedFiles: File[]) => {
    const file = acceptedFiles[0];
    if (!file) return;

    setIsProcessing(true);
    setError(null);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch('http://localhost:8000/compare', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Server error: ${response.statusText}`);
      }

      const data = await response.json();
      
      if (data.success) {
        setResult(data);
      } else {
        throw new Error(data.detail || 'Processing failed');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
    } finally {
      setIsProcessing(false);
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.jpeg', '.jpg', '.png', '.webp', '.bmp'],
    },
    multiple: false,
  });

  const handleDownload = () => {
    if (!result) return;

    const link = document.createElement('a');
    link.href = result.enhanced;
    link.download = `enhanced_${result.filename}`;
    link.click();
  };

  const handleReset = () => {
    setResult(null);
    setError(null);
  };

  return (
    <main className="min-h-screen bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900">
      {/* Header */}
      <header className="border-b border-gray-700/50 backdrop-blur-sm bg-gray-900/50">
        <div className="max-w-7xl mx-auto px-4 py-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-violet-500 to-fuchsia-500 flex items-center justify-center">
                <svg className="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
                </svg>
              </div>
              <div>
                <h1 className="text-xl font-bold text-white">HDRNet</h1>
                <p className="text-xs text-gray-400">Deep Bilateral Learning</p>
              </div>
            </div>
            <a 
              href="/compare"
              className="px-4 py-2 bg-gray-700 hover:bg-gray-600 text-white text-sm rounded-lg transition-colors"
            >
              Dataset Comparison
            </a>
            <a 
              href="https://github.com/Pufyda/image" 
              target="_blank"
              rel="noopener noreferrer"
              className="text-gray-400 hover:text-white transition-colors"
            >
              <svg className="w-6 h-6" fill="currentColor" viewBox="0 0 24 24">
                <path fillRule="evenodd" clipRule="evenodd" d="M12 2C6.477 2 2 6.477 2 12c0 4.42 2.87 8.17 6.84 9.5.5.08.66-.23.66-.5v-1.69c-2.77.6-3.36-1.34-3.36-1.34-.46-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.6.07-.6 1 .07 1.53 1.03 1.53 1.03.87 1.52 2.34 1.07 2.91.83.09-.65.35-1.09.63-1.34-2.22-.25-4.55-1.11-4.55-4.92 0-1.11.38-2 1.03-2.71-.1-.25-.45-1.29.1-2.64 0 0 .84-.27 2.75 1.02.79-.22 1.65-.33 2.5-.33.85 0 1.71.11 2.5.33 1.91-1.29 2.75-1.02 2.75-1.02.55 1.35.2 2.39.1 2.64.65.71 1.03 1.6 1.03 2.71 0 3.82-2.34 4.66-4.57 4.91.36.31.69.92.69 1.85V21c0 .27.16.59.67.5C19.14 20.16 22 16.42 22 12A10 10 0 0012 2z"/>
              </svg>
            </a>
          </div>
        </div>
      </header>

      <div className="max-w-7xl mx-auto px-4 py-8 sm:px-6 lg:px-8">
        {!result ? (
          /* Upload Area */
          <div className="flex flex-col items-center justify-center min-h-[70vh]">
            <div className="text-center mb-8">
              <h2 className="text-4xl font-bold text-white mb-4">
                Enhance Your Images
              </h2>
              <p className="text-gray-400 text-lg max-w-xl">
                Real-time image enhancement powered by deep bilateral learning. 
                Drop an image to see the magic.
              </p>
            </div>

            <div
              {...getRootProps()}
              className={`
                w-full max-w-2xl p-12 border-2 border-dashed rounded-2xl cursor-pointer
                transition-all duration-300 ease-out
                ${isDragActive 
                  ? 'border-violet-500 bg-violet-500/10 scale-105' 
                  : 'border-gray-600 hover:border-gray-500 bg-gray-800/50 hover:bg-gray-800'
                }
              `}
            >
              <input {...getInputProps()} />
              
              <div className="flex flex-col items-center gap-4">
                {isProcessing ? (
                  <>
                    <div className="w-16 h-16 rounded-full border-4 border-violet-500 border-t-transparent animate-spin" />
                    <p className="text-white text-lg">Processing...</p>
                  </>
                ) : (
                  <>
                    <div className="w-20 h-20 rounded-full bg-gradient-to-br from-violet-500/20 to-fuchsia-500/20 flex items-center justify-center">
                      <svg className="w-10 h-10 text-violet-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                      </svg>
                    </div>
                    <div className="text-center">
                      <p className="text-white text-lg font-medium">
                        {isDragActive ? 'Drop your image here' : 'Drag & drop an image'}
                      </p>
                      <p className="text-gray-500 mt-1">or click to browse</p>
                    </div>
                    <p className="text-gray-600 text-sm">
                      Supports JPG, PNG, WebP up to 10MB
                    </p>
                  </>
                )}
              </div>
            </div>

            {error && (
              <div className="mt-6 p-4 bg-red-500/10 border border-red-500/50 rounded-xl text-red-400 max-w-2xl w-full">
                <div className="flex items-center gap-2">
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                  <span>{error}</span>
                </div>
                <p className="text-sm text-red-400/70 mt-2">
                  Make sure the API server is running: <code className="bg-red-500/20 px-2 py-0.5 rounded">python api/main.py</code>
                </p>
              </div>
            )}

            {/* Compare Button */}
            <div className="mt-12">
              <a
                href="/compare"
                className="inline-flex items-center gap-3 px-6 py-3 bg-gradient-to-r from-emerald-500 to-teal-500 hover:from-emerald-600 hover:to-teal-600 text-white font-medium rounded-xl transition-all shadow-lg shadow-emerald-500/25 hover:shadow-emerald-500/40 hover:scale-105"
              >
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
                </svg>
                View Dataset Comparison
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                </svg>
              </a>
              <p className="text-gray-500 text-sm mt-2">Compare model outputs with FiveK ground truth</p>
            </div>

            {/* Features */}
            <div className="mt-12 grid grid-cols-1 md:grid-cols-3 gap-6 w-full max-w-4xl">
              {[
                { icon: '⚡', title: 'Real-time', desc: 'Process images in milliseconds' },
                { icon: '🎨', title: 'Bilateral Learning', desc: 'Advanced color enhancement' },
                { icon: '📱', title: 'Any Resolution', desc: 'Works with any image size' },
              ].map((feature, i) => (
                <div 
                  key={i} 
                  className="p-6 rounded-xl bg-gray-800/50 border border-gray-700/50 
                    transition-all duration-300 ease-out
                    hover:bg-gray-800 hover:border-violet-500/50 hover:shadow-lg hover:shadow-violet-500/10
                    hover:-translate-y-1 hover:scale-[1.02]
                    cursor-default"
                >
                  <div className="text-3xl mb-3 transition-transform duration-300 group-hover:scale-110">{feature.icon}</div>
                  <h3 className="text-white font-semibold mb-1">{feature.title}</h3>
                  <p className="text-gray-500 text-sm">{feature.desc}</p>
                </div>
              ))}
            </div>
          </div>
        ) : (
          /* Results Area */
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-2xl font-bold text-white">Enhancement Result</h2>
                <p className="text-gray-400">
                  Processed in <span className="text-violet-400 font-mono">{result.processing_time_ms.toFixed(1)}ms</span>
                </p>
              </div>
              <div className="flex gap-3">
                <button
                  onClick={handleReset}
                  className="px-4 py-2 rounded-lg bg-gray-700 hover:bg-gray-600 text-white transition-colors"
                >
                  New Image
                </button>
                <button
                  onClick={handleDownload}
                  className="px-4 py-2 rounded-lg bg-gradient-to-r from-violet-500 to-fuchsia-500 hover:from-violet-600 hover:to-fuchsia-600 text-white font-medium transition-all"
                >
                  Download Enhanced
                </button>
              </div>
            </div>

            <ImageComparison
              originalSrc={result.original}
              enhancedSrc={result.enhanced}
            />

            <div className="flex justify-center gap-4 text-sm text-gray-500">
              <span>← Original</span>
              <span>|</span>
              <span>Drag slider to compare</span>
              <span>|</span>
              <span>Enhanced →</span>
            </div>
          </div>
        )}
      </div>

      {/* Footer */}
      <footer className="border-t border-gray-700/50 mt-auto">
        <div className="max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8">
          <p className="text-center text-gray-500 text-sm">
            Based on "Deep Bilateral Learning for Real-Time Image Enhancement" • Gharbi et al., SIGGRAPH 2017
          </p>
        </div>
      </footer>
    </main>
  );
}
