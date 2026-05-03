'use client';

import { useState } from 'react';

export interface ImageMetrics {
  psnr: number;
  ssim: number;
  inference_time_ms: number;
  checkpoint: string;
}

export interface ComparisonSample {
  id: string;
  filename: string;
  original: string;
  target: string;
  output: string;
  metrics?: ImageMetrics;
  error?: string;
}

interface DatasetComparisonCardProps {
  sample: ComparisonSample;
  isLoading?: boolean;
}

function ImageSkeleton() {
  return (
    <div className="w-full aspect-[4/3] bg-gray-700/50 rounded-lg animate-pulse flex items-center justify-center">
      <svg className="w-10 h-10 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
      </svg>
    </div>
  );
}

function ImageRow({ 
  src, 
  label, 
  sublabel, 
  isLoading, 
  hasError,
  accentColor = 'gray'
}: { 
  src: string; 
  label: string; 
  sublabel?: string;
  isLoading?: boolean;
  hasError?: boolean;
  accentColor?: 'gray' | 'blue' | 'green' | 'violet';
}) {
  const [imageError, setImageError] = useState(false);
  
  const colorClasses = {
    gray: 'border-gray-600 text-gray-400',
    blue: 'border-blue-500/50 text-blue-400',
    green: 'border-emerald-500/50 text-emerald-400',
    violet: 'border-violet-500/50 text-violet-400',
  };

  const bgClasses = {
    gray: 'bg-gray-500/10',
    blue: 'bg-blue-500/10',
    green: 'bg-emerald-500/10',
    violet: 'bg-violet-500/10',
  };

  if (isLoading) {
    return (
      <div className="space-y-2">
        <div className={`flex items-center gap-2 px-3 py-1.5 rounded-lg ${bgClasses[accentColor]} w-fit`}>
          <span className={`text-sm font-medium ${colorClasses[accentColor].split(' ')[1]}`}>{label}</span>
        </div>
        <ImageSkeleton />
      </div>
    );
  }

  if (hasError || imageError) {
    return (
      <div className="space-y-2">
        <div className={`flex items-center gap-2 px-3 py-1.5 rounded-lg ${bgClasses[accentColor]} w-fit`}>
          <span className={`text-sm font-medium ${colorClasses[accentColor].split(' ')[1]}`}>{label}</span>
        </div>
        <div className="w-full aspect-[4/3] bg-red-500/10 border border-red-500/30 rounded-lg flex flex-col items-center justify-center gap-2">
          <svg className="w-8 h-8 text-red-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
          </svg>
          <span className="text-red-400 text-sm">Image not found</span>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <div className={`flex items-center gap-2 px-3 py-1.5 rounded-lg ${bgClasses[accentColor]} w-fit`}>
        <span className={`text-sm font-medium ${colorClasses[accentColor].split(' ')[1]}`}>{label}</span>
        {sublabel && <span className="text-xs text-gray-500">{sublabel}</span>}
      </div>
      <div className="relative group overflow-hidden rounded-lg border border-gray-700/50 hover:border-gray-600 transition-colors">
        <img
          src={src}
          alt={label}
          className="w-full aspect-[4/3] object-cover"
          onError={() => setImageError(true)}
        />
        <div className="absolute inset-0 bg-black/60 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center">
          <a 
            href={src} 
            target="_blank" 
            rel="noopener noreferrer"
            className="px-4 py-2 bg-white/10 backdrop-blur-sm rounded-lg text-white text-sm hover:bg-white/20 transition-colors"
          >
            View Full Size
          </a>
        </div>
      </div>
    </div>
  );
}

function MetricsDisplay({ metrics }: { metrics: ImageMetrics }) {
  const metricItems = [
    { label: 'PSNR', value: `${metrics.psnr.toFixed(2)} dB`, good: metrics.psnr > 25 },
    { label: 'SSIM', value: metrics.ssim.toFixed(4), good: metrics.ssim > 0.9 },
    { label: 'Time', value: `${metrics.inference_time_ms.toFixed(1)} ms`, good: metrics.inference_time_ms < 50 },
    { label: 'Model', value: metrics.checkpoint, good: true },
  ];

  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-3 p-4 bg-gray-800/50 rounded-xl border border-gray-700/50">
      {metricItems.map((item, idx) => (
        <div key={idx} className="text-center">
          <div className="text-xs text-gray-500 uppercase tracking-wide mb-1">{item.label}</div>
          <div className={`text-sm font-mono ${item.good ? 'text-emerald-400' : 'text-amber-400'}`}>
            {item.value}
          </div>
        </div>
      ))}
    </div>
  );
}

export default function DatasetComparisonCard({ sample, isLoading }: DatasetComparisonCardProps) {
  if (isLoading) {
    return (
      <div className="bg-gray-800/30 backdrop-blur-sm rounded-2xl border border-gray-700/50 p-6 space-y-6">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-gray-700 rounded-lg animate-pulse" />
          <div className="h-6 w-48 bg-gray-700 rounded animate-pulse" />
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <ImageSkeleton />
          <ImageSkeleton />
          <ImageSkeleton />
        </div>
      </div>
    );
  }

  return (
    <div className="bg-gray-800/30 backdrop-blur-sm rounded-2xl border border-gray-700/50 overflow-hidden hover:border-gray-600/50 transition-colors">
      {/* Card Header */}
      <div className="px-6 py-4 border-b border-gray-700/50 bg-gray-800/50">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-violet-500/20 to-fuchsia-500/20 flex items-center justify-center">
              <svg className="w-5 h-5 text-violet-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
              </svg>
            </div>
            <div>
              <h3 className="text-white font-semibold">{sample.filename}</h3>
              <p className="text-xs text-gray-500">Sample ID: {sample.id}</p>
            </div>
          </div>
          {sample.metrics && (
            <div className="flex items-center gap-2">
              <span className="px-2 py-1 bg-emerald-500/10 text-emerald-400 text-xs rounded-full">
                PSNR: {sample.metrics.psnr.toFixed(1)} dB
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Image Comparison Grid */}
      <div className="p-6 space-y-6">
        {sample.error ? (
          <div className="p-6 bg-red-500/10 border border-red-500/30 rounded-xl text-center">
            <svg className="w-12 h-12 text-red-400 mx-auto mb-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
            <p className="text-red-400 font-medium">Error loading sample</p>
            <p className="text-red-400/70 text-sm mt-1">{sample.error}</p>
          </div>
        ) : (
          <>
            {/* Three-column comparison */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <ImageRow 
                src={sample.original} 
                label="Original / Input"
                accentColor="blue"
              />
              <ImageRow 
                src={sample.target} 
                label="Target / Ground Truth"
                sublabel="FiveK Expert"
                accentColor="green"
              />
              <ImageRow 
                src={sample.output} 
                label="Model Output"
                sublabel="HDRNet"
                accentColor="violet"
              />
            </div>

            {/* Visual Guide */}
            <div className="flex items-center justify-center gap-4 text-sm text-gray-500">
              <span className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-blue-500" />
                Input
              </span>
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
              </svg>
              <span className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-emerald-500" />
                Target
              </span>
              <span className="mx-2">vs</span>
              <span className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-violet-500" />
                Output
              </span>
            </div>

            {/* Metrics */}
            {sample.metrics && <MetricsDisplay metrics={sample.metrics} />}
          </>
        )}
      </div>
    </div>
  );
}
