/** Original text written for the language labs (tokeniser, character model, embeddings, retrieval). */

/** Training text for the BPE tokeniser and the character-level language model. */
export const STORY = `A model learns by making mistakes and fixing them. At first the model knows nothing, so every guess is wrong. The training loop shows the model an example, measures the mistake with a loss, and nudges every weight a little to make that loss smaller. Then it does it again, and again, millions of times. Slowly the model gets better.

The model does not read words the way people do. A tokenizer first cuts the text into tokens, small pieces that are often whole words and sometimes parts of words. Common words become a single token. Rare words are split into smaller pieces that the model has seen before. Each token becomes a vector of numbers, and the model learns which vectors belong together.

A language model has one job: predict the next token. Given the tokens so far, it gives every possible next token a probability. To write a sentence, it picks a token, adds it to the text, and predicts again. If it always picks the most likely token, the writing is safe but dull and it can repeat itself. If it samples with a higher temperature, the writing is more surprising but it can wander off. Good settings sit in between.

Training a large model takes a lot of data and a lot of compute. The data must be clean, the evaluation must be honest, and the results must be checked by people. A model that looks great on the training data can still fail on new data. That is why we keep a test set the model never sees, and why we measure the model on the data it will meet in the real world.

The best engineers are curious. They read the loss curves, they look at the mistakes, and they ask why. They start with a simple baseline, they change one thing at a time, and they write down what they learn. Then they build something useful.`;

/** Held-out sentence for measuring the character model's perplexity. */
export const HELD_OUT = 'The model learns to predict the next token, and the engineers check the results on new data.';

/** Short sentences in a few topic groups, for co-occurrence word embeddings. */
export const EMBEDDING_SENTENCES = [
  'the cat chased the mouse',
  'the dog chased the cat',
  'a dog barked at the cat',
  'the cat drank milk',
  'the dog drank water',
  'a kitten is a young cat',
  'a puppy is a young dog',
  'the puppy played with the kitten',
  'the horse ran in the field',
  'the cow ate grass in the field',
  'a horse and a cow live on the farm',
  'the farmer fed the horse and the cow',
  'the king ruled the kingdom',
  'the queen ruled the kingdom',
  'the prince is the son of the king',
  'the princess is the daughter of the queen',
  'the king and the queen lived in the castle',
  'the prince and the princess lived in the castle',
  'the knight served the king',
  'the knight protected the queen',
  'she ate bread and cheese',
  'he ate rice and beans',
  'we cooked pasta with cheese',
  'they baked bread for breakfast',
  'the soup had rice and beans',
  'she cooked pasta and soup for dinner',
  'bread and soup for lunch',
  'the car drove on the road',
  'the bus drove on the road',
  'a truck carried boxes on the road',
  'the train ran on the track',
  'the bus stopped at the station',
  'the train stopped at the station',
  'the car parked near the station',
  'the model learned from the data',
  'the network learned from the data',
  'we trained the model on the data',
  'we trained the network with gradients',
  'the optimizer updated the weights with gradients',
  'the model has millions of weights',
  'the network has layers of weights',
  'the loss fell as the model trained',
];

/** Words shown in the embedding map, with their topic group. */
export const EMBEDDING_WORDS: Record<string, string> = {
  cat: 'animals',
  dog: 'animals',
  mouse: 'animals',
  kitten: 'animals',
  puppy: 'animals',
  horse: 'farm',
  cow: 'farm',
  farmer: 'farm',
  field: 'farm',
  king: 'royalty',
  queen: 'royalty',
  prince: 'royalty',
  princess: 'royalty',
  knight: 'royalty',
  castle: 'royalty',
  bread: 'food',
  cheese: 'food',
  rice: 'food',
  beans: 'food',
  pasta: 'food',
  soup: 'food',
  car: 'transport',
  bus: 'transport',
  truck: 'transport',
  train: 'transport',
  station: 'transport',
  road: 'transport',
  model: 'machine learning',
  network: 'machine learning',
  data: 'machine learning',
  weights: 'machine learning',
  gradients: 'machine learning',
};

/** A small knowledge base for the RAG lab: an imaginary company's internal docs. */
export const KNOWLEDGE_BASE: { title: string; text: string }[] = [
  {
    title: 'Vacation policy',
    text: 'Full-time employees receive twenty-five days of paid vacation per year. Vacation days accrue monthly and up to five unused days can be carried over into the next year. Requests longer than ten consecutive days need approval from your manager at least one month in advance.',
  },
  {
    title: 'Expense reports',
    text: 'Submit expense reports within thirty days of the purchase. Attach a receipt for every item over twenty dollars. Travel meals are reimbursed up to sixty dollars per day. Reports are paid with the next payroll after finance approves them.',
  },
  {
    title: 'On-call rotation',
    text: 'Engineers join the on-call rotation after their first three months. A shift lasts one week, starting Monday at ten in the morning. The on-call engineer must acknowledge a page within fifteen minutes and receives an extra day off for every week on call.',
  },
  {
    title: 'Model deployment',
    text: 'Every new model version must pass the offline evaluation suite before deployment. It is then released to five percent of traffic as a canary for at least forty-eight hours. If the error rate or latency gets worse, the release is rolled back automatically.',
  },
  {
    title: 'GPU cluster access',
    text: 'Request access to the training cluster through the infrastructure portal. Each team has a weekly quota of GPU hours. Jobs that run longer than seventy-two hours must use checkpointing so they can be restarted after preemption.',
  },
  {
    title: 'Data retention',
    text: 'Customer logs are kept for ninety days and then deleted. Training datasets that contain personal information must be anonymised before use. Deletion requests from customers are processed within fourteen days.',
  },
  {
    title: 'Laptop security',
    text: 'Company laptops must use full-disk encryption and lock after five minutes of inactivity. Report a lost or stolen laptop to the security team within one hour. Never store customer data on a personal device.',
  },
  {
    title: 'Parental leave',
    text: 'New parents receive sixteen weeks of fully paid parental leave, which can be taken any time during the first year after the birth or adoption. Leave can be split into up to three separate blocks.',
  },
];

/** Test questions for the RAG lab, each with the document that answers it. */
export const RAG_QUESTIONS: { q: string; doc: number }[] = [
  { q: 'How many vacation days do I get each year?', doc: 0 },
  { q: 'How much time off do I get annually?', doc: 0 },
  { q: 'Can I carry unused holiday into next year?', doc: 0 },
  { q: 'What is the daily limit for meals when travelling?', doc: 1 },
  { q: 'How much can I spend on food on a business trip?', doc: 1 },
  { q: 'When do I need a receipt?', doc: 1 },
  { q: 'How fast must I respond when I get paged?', doc: 2 },
  { q: 'What do I get for being on call?', doc: 2 },
  { q: 'How long does a canary release run?', doc: 3 },
  { q: 'What happens if latency increases after a release?', doc: 3 },
  { q: 'How do I get GPU hours for training?', doc: 4 },
  { q: 'What must long training jobs use?', doc: 4 },
  { q: 'How long are customer logs kept?', doc: 5 },
  { q: 'How quickly are deletion requests handled?', doc: 5 },
  { q: 'What should I do if my laptop is stolen?', doc: 6 },
  { q: 'Who do I tell if my computer goes missing?', doc: 6 },
  { q: 'How long is parental leave?', doc: 7 },
  { q: 'How much leave do I get after adopting a child?', doc: 7 },
];
