export interface GpuTelemetry {
  available: boolean;
  index?: number;
  name: string;
  vram_total_mb: number;
  vram_used_mb: number;
  vram_free_mb: number;
  utilization_percent: number;
  temperature_c: number;
  power_watts: number;
  error?: string;
}

export interface SystemTelemetry {
  ram_total_mb: number;
  ram_used_mb: number;
  ram_available_mb: number;
  ram_percent: number;
  swap_total_mb: number;
  swap_used_mb: number;
  swap_percent: number;
  cpu_percent: number;
  cpu_physical_cores: number;
  cpu_logical_cores: number;
  disk_total_gb: number;
  disk_free_gb: number;
}

export interface SystemStatusResponse {
  status: string;
  app: {
    name: string;
    version: string;
    author: string;
    language: string;
  };
  telemetry: {
    gpu: GpuTelemetry;
    system: SystemTelemetry;
  };
}

export interface DoctorCheck {
  name: string;
  target: string;
  measured: string;
  status: "pass" | "warn" | "fail" | "info";
  fix: string | null;
}

export interface DoctorResponse {
  status: "healthy" | "warning";
  checks: DoctorCheck[];
}

export interface FreeMemoryResponse {
  status: string;
  message_tr: string;
  telemetry: SystemStatusResponse["telemetry"];
}

export async function fetchSystemStatus(): Promise<SystemStatusResponse> {
  const res = await fetch("/api/system/status");
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchDoctorDiagnostics(): Promise<DoctorResponse> {
  const res = await fetch("/api/system/doctor");
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return res.json();
}

export async function freeMemory(): Promise<FreeMemoryResponse> {
  const res = await fetch("/api/system/free-memory", { method: "POST" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return res.json();
}
