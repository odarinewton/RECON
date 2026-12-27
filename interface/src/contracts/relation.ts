/** Directed finite-difference relation between two observations. */
export interface RelationEdgeDTO {
  readonly source_id: string;
  readonly target_id: string;
  readonly input_delta: readonly number[];
  readonly output_delta: readonly number[];
}

export interface RelationGraphSummaryDTO {
  readonly node_count: number;
  readonly edge_count: number;
  readonly input_dimension: number;
  readonly output_dimension: number;
  readonly input_representation_id: string;
  readonly output_representation_id: string;
}
