import React from 'react';
import { Upload } from 'lucide-react';
import type { StudioTab } from '../types/studio';

interface TopBarProps {
  activeTab: StudioTab;
  onSelectTab: (tab: StudioTab) => void;
  onTriggerUpload: () => void;
}

const NAV_ITEMS: { id: StudioTab; label: string; mobileLabel: string }[] = [
  { id: 'studio', label: 'Estúdio 9:16', mobileLabel: 'Estúdio' },
  { id: 'parts', label: 'Partes & Cortes', mobileLabel: 'Partes' },
  { id: 'server', label: 'Servidor Python', mobileLabel: 'Servidor' },
];

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onSelectTab,
  onTriggerUpload,
}) => {
  return (
    <header className="sticky top-0 z-30 border-b border-[#263042] bg-[#0B0E14]/95 backdrop-blur-sm">
      <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-2 px-3 sm:h-16 sm:gap-8 sm:px-6">
        {/* Zone 1: Brand Wordmark Only */}
        <button
          type="button"
          onClick={() => onSelectTab('studio')}
          className="shrink-0 whitespace-nowrap font-display text-sm font-bold tracking-tight text-[#F1F5F9] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#F59E0B] sm:text-lg"
        >
          NovelaCut<span className="hidden sm:inline"> Studio</span>
        </button>

        {/* Zone 2: Primary Navigation */}
        <nav aria-label="Navegação principal" className="flex items-center gap-0.5 sm:gap-2">
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`whitespace-nowrap rounded-md px-2 py-1.5 text-xs font-medium transition-colors sm:px-3.5 sm:py-2 sm:text-sm ${
                  isActive
                    ? 'bg-[#181F2E] text-[#F59E0B] ring-1 ring-inset ring-[#F59E0B]/40'
                    : 'text-[#94A3B8] hover:bg-[#121722] hover:text-[#F1F5F9]'
                }`}
              >
                <span className="hidden sm:inline">{item.label}</span>
                <span className="sm:hidden">{item.mobileLabel}</span>
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Single Primary CTA */}
        <button
          type="button"
          onClick={onTriggerUpload}
          className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md bg-[#F59E0B] px-2.5 py-1.5 text-xs font-semibold text-[#0B0E14] transition-colors hover:bg-[#D97706] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#F59E0B] focus-visible:ring-offset-2 focus-visible:ring-offset-[#0B0E14] sm:gap-2 sm:px-4 sm:py-2 sm:text-sm"
        >
          <Upload className="h-3.5 w-3.5 sm:h-4 sm:w-4" aria-hidden="true" />
          <span className="hidden sm:inline">Carregar Vídeo 16:9</span>
          <span className="sm:hidden">Upload</span>
        </button>
      </div>
    </header>
  );
};
