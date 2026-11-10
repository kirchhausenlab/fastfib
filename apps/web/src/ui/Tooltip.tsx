import { cloneElement, useId } from "react";
import type { ReactElement } from "react";

import { cx } from "../lib/cx";
import styles from "./Tooltip.module.css";

export function Tooltip({
  content,
  children,
  block = false,
  className,
}: {
  content: string;
  children: ReactElement<{ "aria-describedby"?: string }>;
  block?: boolean;
  className?: string;
}) {
  const id = useId();
  const describedBy = [children.props["aria-describedby"], id].filter(Boolean).join(" ");
  const trigger = cloneElement(children, { "aria-describedby": describedBy });
  const Root = block ? "div" : "span";

  return (
    <Root className={cx(styles.anchor, block ? styles.block : styles.inline, className)}>
      {trigger}
      <TooltipBubble id={id}>{content}</TooltipBubble>
    </Root>
  );
}

export function TooltipBubble({ id, children }: { id: string; children: string }) {
  return (
    <span id={id} role="tooltip" className={styles.bubble}>
      {children}
    </span>
  );
}

export { styles as tooltipStyles };
