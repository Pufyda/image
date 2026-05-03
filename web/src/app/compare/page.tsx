'use client';

import { useState, useEffect } from 'react';
import DatasetComparisonCard, { ComparisonSample } from '@/components/DatasetComparisonCard';
import Link from 'next/link';

const API_BASE = 'http://localhost:8000';

export default function ComparePage() {
  const [samples, setSamples] = useState<ComparisonSample[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<'all' | 'good' | 'poor'>('all');
  const [sortBy, setSortBy] = useState<'filename' | 'psnr' | 'ssim'>('filename');

  useEffect(() => {
    fetchSamples();
  }, []);

  const fetchSamples = async () => {
    setIsLoading(true);
    setError(null);
    
    try {
      const response = await fetch(`${API_BASE}/dataset/samples`);
      
      if (!response.ok) {
        throw new Error(`Failed to fetch samples: ${response.statusText}`);
      }
      
      const data = await response.json();
      setSamples(data.samples || []);
    } catch (err) {
      console.error('Error fetching samples:', err);
      setError(err instanceof Error ? err.message : 'Failed to load samples');
      
      // Load mock data for demo
      setSamples(getMockSamples());
    } finally {
      setIsLoading(false);
    }
  };

  // Filter and sort samples
  const filteredSamples = samples
    .filter(sample => {
      if (filter === 'all') return true;
      if (!sample.metrics) return filter === 'poor';
      if (filter === 'good') return sample.metrics.psnr >= 20;
      return sample.metrics.psnr < 20;
    })
    .sort((a, b) => {
      if (sortBy === 'filename') return a.filename.localeCompare(b.filename);
      if (!a.metrics || !b.metrics) return 0;
      if (sortBy === 'psnr') return b.metrics.psnr - a.metrics.psnr;
      return b.metrics.ssim - a.metrics.ssim;
    });

  // Calculate aggregate stats
  const stats = samples.reduce(
    (acc, sample) => {
      if (sample.metrics) {
        acc.totalPsnr += sample.metrics.psnr;
        acc.totalSsim += sample.metrics.ssim;
        acc.totalTime += sample.metrics.inference_time_ms;
        acc.count++;
      }
      return acc;
    },
    { totalPsnr: 0, totalSsim: 0, totalTime: 0, count: 0 }
  );

  const avgPsnr = stats.count > 0 ? stats.totalPsnr / stats.count : 0;
  const avgSsim = stats.count > 0 ? stats.totalSsim / stats.count : 0;
  const avgTime = stats.count > 0 ? stats.totalTime / stats.count : 0;

  return (
    <main className="min-h-screen bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900">
      {/* Header */}
      <header className="border-b border-gray-700/50 backdrop-blur-sm bg-gray-900/50 sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 py-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Link href="/" className="flex items-center gap-3 hover:opacity-80 transition-opacity">
                <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-violet-500 to-fuchsia-500 flex items-center justify-center">
                  <svg className="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
                  </svg>
                </div>
                <div>
                  <h1 className="text-xl font-bold text-white">HDRNet</h1>
                  <p className="text-xs text-gray-400">Dataset Comparison</p>
                </div>
              </Link>
            </div>
            
            <div className="flex items-center gap-4">
              <Link 
                href="/"
                className="text-gray-400 hover:text-white transition-colors text-sm"
              >
                ← Back to Enhance
              </Link>
              <button
                onClick={fetchSamples}
                className="px-4 py-2 bg-gray-700 hover:bg-gray-600 text-white text-sm rounded-lg transition-colors flex items-center gap-2"
              >
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
                </svg>
                Refresh
              </button>
            </div>
          </div>
        </div>
      </header>

      <div className="max-w-7xl mx-auto px-4 py-8 sm:px-6 lg:px-8">
        {/* Page Title */}
        <div className="mb-8">
          <h2 className="text-3xl font-bold text-white mb-2">Dataset Evaluation</h2>
          <p className="text-gray-400">
            Compare HDRNet model outputs against FiveK ground truth images
          </p>
        </div>

        {/* Stats Overview */}
        {!isLoading && samples.length > 0 && (
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4 mb-8">
            <div className="p-4 bg-gray-800/50 rounded-xl border border-gray-700/50">
              <div className="text-sm text-gray-500 mb-1">Total Samples</div>
              <div className="text-2xl font-bold text-white">{samples.length}</div>
            </div>
            <div className="p-4 bg-gray-800/50 rounded-xl border border-gray-700/50">
              <div className="text-sm text-gray-500 mb-1">Avg PSNR</div>
              <div className="text-2xl font-bold text-emerald-400">{avgPsnr.toFixed(2)} dB</div>
            </div>
            <div className="p-4 bg-gray-800/50 rounded-xl border border-gray-700/50">
              <div className="text-sm text-gray-500 mb-1">Avg SSIM</div>
              <div className="text-2xl font-bold text-blue-400">{avgSsim.toFixed(4)}</div>
            </div>
            <div className="p-4 bg-gray-800/50 rounded-xl border border-gray-700/50">
              <div className="text-sm text-gray-500 mb-1">Avg Time</div>
              <div className="text-2xl font-bold text-violet-400">{avgTime.toFixed(1)} ms</div>
            </div>
            <div className="p-4 bg-gray-800/50 rounded-xl border border-gray-700/50">
              <div className="text-sm text-gray-500 mb-1">Model</div>
              <div className="text-lg font-mono text-amber-400 truncate">best_model.pth</div>
            </div>
          </div>
        )}

        {/* Filters and Sort */}
        <div className="flex flex-wrap items-center gap-4 mb-6">
          <div className="flex items-center gap-2">
            <span className="text-sm text-gray-500">Filter:</span>
            <div className="flex rounded-lg overflow-hidden border border-gray-700">
              {(['all', 'good', 'poor'] as const).map((f) => (
                <button
                  key={f}
                  onClick={() => setFilter(f)}
                  className={`px-3 py-1.5 text-sm transition-colors ${
                    filter === f
                      ? 'bg-violet-500 text-white'
                      : 'bg-gray-800 text-gray-400 hover:text-white'
                  }`}
                >
                  {f === 'all' ? 'All' : f === 'good' ? 'Good (≥20dB)' : 'Poor (<20dB)'}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-sm text-gray-500">Sort by:</span>
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as typeof sortBy)}
              className="px-3 py-1.5 bg-gray-800 border border-gray-700 rounded-lg text-sm text-white focus:border-violet-500 focus:outline-none"
            >
              <option value="filename">Filename</option>
              <option value="psnr">PSNR (High to Low)</option>
              <option value="ssim">SSIM (High to Low)</option>
            </select>
          </div>

          <div className="ml-auto text-sm text-gray-500">
            Showing {filteredSamples.length} of {samples.length} samples
          </div>
        </div>

        {/* Error State */}
        {error && (
          <div className="mb-6 p-4 bg-amber-500/10 border border-amber-500/30 rounded-xl">
            <div className="flex items-start gap-3">
              <svg className="w-5 h-5 text-amber-400 mt-0.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
              </svg>
              <div>
                <p className="text-amber-400 font-medium">Could not connect to API</p>
                <p className="text-amber-400/70 text-sm mt-1">
                  {error}. Showing demo data instead.
                </p>
                <p className="text-amber-400/50 text-xs mt-2">
                  Make sure the API is running: <code className="bg-amber-500/20 px-2 py-0.5 rounded">python api/main.py</code>
                </p>
              </div>
            </div>
          </div>
        )}

        {/* Loading State */}
        {isLoading && (
          <div className="space-y-6">
            {[1, 2, 3].map((i) => (
              <DatasetComparisonCard key={i} sample={{} as ComparisonSample} isLoading />
            ))}
          </div>
        )}

        {/* Empty State */}
        {!isLoading && filteredSamples.length === 0 && (
          <div className="text-center py-16">
            <div className="w-20 h-20 mx-auto mb-4 rounded-full bg-gray-800 flex items-center justify-center">
              <svg className="w-10 h-10 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
              </svg>
            </div>
            <h3 className="text-xl font-semibold text-white mb-2">No samples found</h3>
            <p className="text-gray-500 max-w-md mx-auto">
              {filter !== 'all' 
                ? 'Try changing the filter to see more samples.'
                : 'Add image pairs to the dataset folders to see comparisons.'}
            </p>
          </div>
        )}

        {/* Sample Cards */}
        {!isLoading && filteredSamples.length > 0 && (
          <div className="space-y-6">
            {filteredSamples.map((sample) => (
              <DatasetComparisonCard key={sample.id} sample={sample} />
            ))}
          </div>
        )}
      </div>

      {/* Footer */}
      <footer className="border-t border-gray-700/50 mt-16">
        <div className="max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8">
          <p className="text-center text-gray-500 text-sm">
            HDRNet Dataset Evaluation • Comparing model outputs against FiveK ground truth
          </p>
        </div>
      </footer>
    </main>
  );
}

// Mock data for demo when API is not available
function getMockSamples(): ComparisonSample[] {
  return Array.from({ length: 6 }, (_, i) => {
    const id = String(i + 1).padStart(4, '0');
    return {
      id,
      filename: `image_${id}.jpg`,
      original: `/api/images/input/image_${id}.jpg`,
      target: `/api/images/output/image_${id}.jpg`,
      output: `/api/images/enhanced/image_${id}.jpg`,
      metrics: {
        psnr: 18 + Math.random() * 8,
        ssim: 0.85 + Math.random() * 0.12,
        inference_time_ms: 15 + Math.random() * 20,
        checkpoint: 'best_model.pth',
      },
    };
  });
}
