import type { AgentEvent } from '../api/chat';

export type ChatMessage = {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  events?: AgentEvent[];
};

type MessageBubbleProps = {
  message: ChatMessage;
};

export function MessageBubble({ message }: MessageBubbleProps) {
  const isUser = message.role === 'user';

  return (
    <article className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div
        className={`max-w-[82%] rounded-md px-4 py-3 text-sm leading-7 shadow-sm ${
          isUser
            ? 'bg-[#1e4d4a] text-white'
            : 'border border-[#d8d0c3] bg-[#fffaf0] text-[#26231f]'
        }`}
      >
        <p className="whitespace-pre-wrap">{message.content}</p>
        {!isUser && message.events?.length ? (
          <div className="mt-3 flex flex-wrap gap-2 border-t border-[#e4dacb] pt-2 text-xs text-[#766c5f]">
            {message.events.slice(0, 3).map((event) => (
              <span key={`${message.id}-${event.type}`}>{event.label}</span>
            ))}
          </div>
        ) : null}
      </div>
    </article>
  );
}

