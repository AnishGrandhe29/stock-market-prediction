import type { Metadata } from 'next';
import './globals.css';
import Shell from '@/components/Shell';
import { ModeProvider } from '@/lib/mode';

export const metadata: Metadata = {
    title: 'NIFTY Pre-Market Terminal',
    description: 'Probabilistic NIFTY 50 open, direction and range forecasts with validated edge and trade levels.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
    return (
        <html lang="en" data-theme="dark">
            <body>
                <ModeProvider>
                    <Shell>{children}</Shell>
                </ModeProvider>
            </body>
        </html>
    );
}
