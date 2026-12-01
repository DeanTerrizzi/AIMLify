import { Link } from 'react-router-dom';
import { Mascot } from '@/components/Mascot';
import { Button } from '@/components/ui';

export function NotFound() {
  return (
    <div className="grid place-items-center py-24 text-center">
      <Mascot size={140} mood="wow" />
      <h1 className="mt-6 font-display text-3xl font-bold text-ink">Lost in latent space</h1>
      <p className="mt-2 text-muted">This page wandered off the edge of the training data.</p>
      <Link to="/" className="mt-6">
        <Button variant="primary">Back to the input layer</Button>
      </Link>
    </div>
  );
}
