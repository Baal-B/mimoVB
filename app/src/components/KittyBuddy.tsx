import { AnimatePresence, motion } from "framer-motion";
import { useMemo } from "react";
import type { KittyState } from "../lib/events";
import { useMyAgent } from "../lib/store";
import "./kitty.css";

// Kitty is the computer-use helper. She pops up while she works on the screen
// (agent "kitty.state" events) and leaves a few seconds after she's finished.
// GIFs live in public/characters/<STYLE>/<state>-<n>.gif
// "kitty-cozy" = recoloured to MyAgent's palette (tools/restyle_kitty.py in the kit);
// "kitty" = the original black-and-white drawings.
const STYLE = "kitty-cozy";
const GIFS: Record<KittyState, number> = { hi: 1, listening: 3, working: 1, done: 2, stuck: 2, bye: 2 };
const LABEL: Record<KittyState, string> = {
  hi: "Kitty's here!",
  working: "Kitty is using the computer",
  listening: "Kitty needs your OK",
  done: "Kitty's done!",
  stuck: "Kitty got stuck",
  bye: "Kitty stopped",
};

export function KittyBuddy({ size = 120, where = "stage" }: { size?: number; where?: "stage" | "companion" }) {
  const kitty = useMyAgent((s) => s.kitty);
  const src = useMemo(() => {
    if (!kitty) return null;
    const n = 1 + Math.floor(Math.random() * GIFS[kitty.state]);
    return `./characters/${STYLE}/${kitty.state}-${n}.gif`;
  }, [kitty?.state, kitty?.id]);

  return (
    <AnimatePresence>
      {kitty && src && (
        <motion.div
          key="kitty"
          className={`kitty-buddy kitty-${where}`}
          data-state={kitty.state}
          initial={{ opacity: 0, y: 14, scale: 0.8 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: 10, scale: 0.85 }}
          transition={{ type: "spring", stiffness: 360, damping: 24 }}
          role="status"
          aria-live="polite"
        >
          <img src={src} alt="" width={size} height={size} draggable={false} />
          <span className="kitty-label">{LABEL[kitty.state]}</span>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
