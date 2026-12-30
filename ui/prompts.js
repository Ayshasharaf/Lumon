/** Folder-aware prompt presets — short text for users, modes for the API. */

export function clientLabel(collection) {
  if (!collection) return '';
  const leaf = collection.split('/').filter(Boolean).pop() || collection;
  return leaf.replace(/[-_]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function clientName(collection) {
  const label = clientLabel(collection);
  return label || 'the client';
}

/**
 * @param {string} collection
 * @returns {{ label: string, query: string, group: 'draft'|'ask', outputMode?: string, sessionLabel: string }[]}
 */
export function getPromptPresets(collection = '') {
  const who = clientName(collection);
  const scope = collection ? ` for ${who} (folder: ${collection})` : '';

  const drafts = [
    {
      label: 'Draft email',
      sessionLabel: 'Draft client email',
      group: 'draft',
      outputMode: 'draft',
      query:
        `Draft a professional client email${scope} using our project documents. ` +
        'Include subject line and body (under 150 words) with dates and next steps.',
    },
    {
      label: 'WhatsApp update',
      sessionLabel: 'WhatsApp update',
      group: 'draft',
      outputMode: 'draft',
      query:
        `Write a short WhatsApp project update${scope} from our documents. ` +
        'Max 3 sentences, friendly and professional.',
    },
    {
      label: 'Service ticket',
      sessionLabel: 'Service ticket',
      group: 'draft',
      outputMode: 'draft',
      query:
        `Draft a service-desk ticket${scope}: title, description, steps taken, and next actions.`,
    },
    {
      label: 'Handover note',
      sessionLabel: 'Engineer handover',
      group: 'draft',
      outputMode: 'draft',
      query:
        `Create an engineer handover${scope}: done, pending, risks, and contacts. Use bullet points.`,
    },
  ];

  const asks = [
    {
      label: collection ? `About ${clientLabel(collection)}` : 'Main topics',
      sessionLabel: collection ? `About ${clientLabel(collection)}` : 'Summary',
      group: 'ask',
      query: collection
        ? `What do we know about ${who}? Projects, dates, contacts, and open items.`
        : 'Summarize the main topics in my documents.',
    },
    {
      label: 'Action items',
      sessionLabel: 'Action items',
      group: 'ask',
      query: collection
        ? `List tasks, owners, and deadlines for ${who}.`
        : 'What tasks, action items, and deadlines are in my documents?',
    },
    {
      label: 'Meeting recap',
      sessionLabel: 'Meeting recap',
      group: 'ask',
      query: collection
        ? `Summarize decisions and follow-ups from meeting notes${scope}.`
        : 'Summarize decisions and follow-ups from my meeting notes.',
    },
    {
      label: 'List files',
      sessionLabel: 'File list',
      group: 'ask',
      query: 'List my indexed files.',
    },
  ];

  return [...drafts, ...asks];
}

export function getCollectionHint(collection, fileCount) {
  if (!collection) {
    return 'Choose a client or project folder above to focus answers.';
  }
  const label = clientLabel(collection);
  const count = fileCount != null ? ` · ${fileCount} file${fileCount === 1 ? '' : 's'}` : '';
  return `Focused on ${label}${count}.`;
}
