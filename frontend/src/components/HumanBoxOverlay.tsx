import React from 'react';
import type { HumanBoundingBox } from '../types';

interface HumanBoxOverlayProps {
  boxes: HumanBoundingBox[];
  frameWidth: number;
  frameHeight: number;
  fit: 'cover' | 'contain';
}

export const HumanBoxOverlay: React.FC<HumanBoxOverlayProps> = ({
  boxes,
  frameWidth,
  frameHeight,
  fit,
}) => {
  if (!boxes.length || frameWidth <= 0 || frameHeight <= 0) {
    return null;
  }

  const strokeWidth = Math.max(2, frameWidth / 220);
  const fontSize = Math.max(12, Math.round(frameWidth / 40));
  const pillHeight = fontSize + 8;

  return (
    <svg
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 w-full h-full z-10"
      viewBox={`0 0 ${frameWidth} ${frameHeight}`}
      preserveAspectRatio={fit === 'cover' ? 'xMidYMid slice' : 'xMidYMid meet'}
    >
      {boxes.map((box, idx) => {
        const x = Math.max(0, box.x1);
        const y = Math.max(0, box.y1);
        const width = Math.max(4, Math.min(frameWidth, box.x2) - x);
        const height = Math.max(4, Math.min(frameHeight, box.y2) - y);
        const label = `MANUSIA ${Math.round(box.conf * 100)}%`;
        const pillWidth = Math.max(92, label.length * fontSize * 0.62 + 12);
        const pillY = y >= pillHeight + 2 ? y - pillHeight : y;

        return (
          <g key={`${idx}-${Math.round(x)}-${Math.round(y)}`}>
            <rect
              x={x}
              y={y}
              width={width}
              height={height}
              rx={Math.max(4, strokeWidth * 2)}
              fill="rgba(245, 158, 11, 0.14)"
              stroke="#f59e0b"
              strokeWidth={strokeWidth}
            />
            <rect
              x={x}
              y={pillY}
              width={Math.min(pillWidth, frameWidth - x)}
              height={pillHeight}
              rx={4}
              fill="#f59e0b"
            />
            <text
              x={x + 6}
              y={pillY + fontSize}
              fill="#0f172a"
              fontSize={fontSize}
              fontWeight={800}
              fontFamily="system-ui, -apple-system, sans-serif"
            >
              {label}
            </text>
          </g>
        );
      })}
    </svg>
  );
};
