"use client";

import { useEffect, useRef, useState } from "react";
import dynamic from "next/dynamic";
import type { GraphData } from "@/lib/types";
import { fetchGraph } from "@/lib/api";

const ForceGraph2D = dynamic(() => import("react-force-graph-2d"), { ssr: false });

interface Props {
  highlightDrugs?: string[];
}

export default function GraphViewer({ highlightDrugs = [] }: Props) {
  const [graph, setGraph] = useState<GraphData | null>(null);
  const [collapsed, setCollapsed] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetchGraph().then(setGraph);
  }, []);

  if (!graph) return null;

  const fgData = {
    nodes: graph.nodes.map((n) => ({
      id: n.id,
      label: n.label,
      type: n.type,
      color: highlightDrugs.includes(n.id)
        ? "#ef4444"
        : n.type === "drug"
          ? "#3b82f6"
          : n.type === "disease"
            ? "#10b981"
            : "#f59e0b",
    })),
    links: graph.edges.map((e) => ({
      source: e.source,
      target: e.target,
      relation: e.relation,
      color: e.relation === "interaction" ? "#ef4444" : e.relation === "adverse_effect" ? "#f59e0b" : "#d1d5db",
    })),
  };

  return (
    <div className="bg-white rounded-lg shadow" ref={containerRef}>
      <button
        onClick={() => setCollapsed(!collapsed)}
        className="w-full p-4 text-left font-semibold text-gray-800 flex items-center justify-between"
      >
        Knowledge Graph
        <span>{collapsed ? "▼" : "▲"}</span>
      </button>

      {!collapsed && (
        <div className="h-[400px] border-t">
          <ForceGraph2D
            graphData={fgData}
            nodeLabel={(node: { label: string }) => node.label}
            nodeColor={(node: { color: string }) => node.color}
            linkColor={(link: { color: string }) => link.color}
            linkDirectionalArrowLength={4}
            linkDirectionalArrowRelPos={1}
            nodeCanvasObject={(node: { x: number; y: number; label: string; color: string }, ctx: CanvasRenderingContext2D) => {
              ctx.fillStyle = node.color;
              ctx.beginPath();
              ctx.arc(node.x, node.y, 6, 0, 2 * Math.PI);
              ctx.fill();
              ctx.fillStyle = "#1f2937";
              ctx.font = "10px sans-serif";
              ctx.textAlign = "center";
              ctx.fillText(node.label, node.x, node.y + 14);
            }}
            width={containerRef.current?.offsetWidth || 800}
            height={380}
          />
        </div>
      )}
    </div>
  );
}
