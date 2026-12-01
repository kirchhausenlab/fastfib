import { cloneElement, useId } from "react";
import type { ReactElement } from "react";

import { cx } from "../lib/cx";
import styles from "./Tooltip.module.css";

export type TooltipPlacement = "top" | "bottom";
export type TooltipAlign = "left" | "right";

export function Tooltip({
  content,
  children,
  block = false,
  placement = "top",
  align = "left",
  className,
}: {
  content: string;
  children: ReactElement<{ "aria-describedby"?: string }>;
  block?: boolean;
  placement?: TooltipPlacement;
  align?: TooltipAlign;
  className?: string;
}) {
  const id = useId();
  const describedBy = [children.props["aria-describedby"], id].filter(Boolean).join(" ");
  const trigger = cloneElement(children, { "aria-describedby": describedBy });
  const Root = block ? "div" : "span";

  return (
    <Root className={cx(styles.anchor, block ? styles.block : styles.inline, className)}>
      {trigger}
      <TooltipBubble id={id} placement={placement} align={align}>
        {content}
      </TooltipBubble>
    </Root>
  );
}

export function TooltipBubble({
  id,
  placement = "top",
  align = "left",
  children,
}: {
  id: string;
  placement?: TooltipPlacement;
  align?: TooltipAlign;
  children: string;
}) {
  return (
    <span
      id={id}
      role="tooltip"
      className={cx(styles.bubble, placement === "bottom" && styles.bottom, align === "right" && styles.alignRight)}
    >
      {children}
    </span>
  );
}

export { styles as tooltipStyles };
