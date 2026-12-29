import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.*;
import java.util.*;

/**
 * Mycelia v0.6 Genuine COMSOL Multiphysics 5.4 Finite Element (FEM) Multi-Regime Solver.
 *
 * Solves 6 distinct 2D Advection-Diffusion-Reaction / Darcy Seepage transient PDE regimes
 * (3 physical eras x 2 regimes/era) on a real unstructured triangular FEM mesh using COMSOL 5.4's
 * implicit BDF time-dependent solver:
 *   d_a * du/dt + div(-D * grad(u)) + (ux, uy) . grad(u) + lam * u = f(x, y, t)
 *
 * Outputs:
 *   1. 6 canonical openable COMSOL 5.4 project files: comsol_regime0..5.mph
 *   2. 6 dense 33x33 FEM field snapshot CSVs: comsol_grid_regime0..5.csv (for visual contour verification)
 *   3. 180 distinct randomized FEM transient probe trajectories (30 parametric runs x 6 regimes)
 *      evaluated via COMSOL FEM shape functions at 8 exact Domain Point Probes (P1..P8) over 21 time points:
 *      comsol_fem_180runs_probes.csv (genuine COMSOL 5.4 FEM numbers!)
 */
public class MyceliaComsolSim {

  static final double[][] PROBES = new double[][]{
      {-0.72, -0.52},
      { 0.00, -0.76},
      { 0.72, -0.52},
      { 0.72,  0.52},
      { 0.00,  0.76},
      {-0.72,  0.52},
      {-0.28,  0.00},
      { 0.28,  0.00}
  };

  static final String[] REGIME_NAMES = new String[]{
      "regime0_steady_darcy",
      "regime1_periodic_inlet",
      "regime2_adsorption_breakthrough",
      "regime3_internal_crack_leak",
      "regime4_dual_source_plume",
      "regime5_barrier_breach_shock"
  };

  static void writeProbeCoordFile(String path) throws IOException {
    PrintWriter pw = new PrintWriter(new FileWriter(path));
    try {
      for (int i = 0; i < PROBES.length; i++) {
        pw.printf(Locale.US, "%.6f %.6f%n", PROBES[i][0], PROBES[i][1]);
      }
    } finally {
      pw.close();
    }
  }

  static void parseSingleRunExport(
      String tmpCsv,
      int runId,
      int regimeId,
      double uScale,
      double dScale,
      PrintWriter masterOut
  ) throws IOException {
    int probeIdx = 0;
    BufferedReader br = new BufferedReader(new FileReader(tmpCsv));
    try {
      String line;
      while ((line = br.readLine()) != null) {
        String s = line.trim();
        if (s.length() == 0 || s.startsWith("%")) continue;
        String[] parts = s.split(",");
        if (parts.length < 5) continue;
        StringBuilder sb = new StringBuilder();
        sb.append(runId).append(",")
          .append(regimeId).append(",")
          .append(probeIdx).append(",")
          .append(String.format(Locale.US, "%.4f", uScale)).append(",")
          .append(String.format(Locale.US, "%.4f", dScale));
        for (int k = 0; k < parts.length; k++) {
          sb.append(",").append(parts[k].trim());
        }
        masterOut.println(sb.toString());
        probeIdx++;
      }
    } finally {
      br.close();
    }
  }

  public static void main(String[] args) throws Exception {
    int runsPerRegime = 30; // 30 x 6 = 180 genuine COMSOL 5.4 FEM transient runs
    if (args.length >= 1) {
      runsPerRegime = Integer.parseInt(args[0]);
    }
    long tStart = System.currentTimeMillis();
    System.out.println("[COMSOL-FEM] Initializing COMSOL 5.4 standalone kernel...");
    ModelUtil.initStandalone(false);

    writeProbeCoordFile("comsol_probes_8xy.txt");

    // Build ONE unified parameterized 2D FEM model on [-1, 1] x [-1, 1]
    Model model = ModelUtil.create("MyceliaFEM");
    model.param().set("D_val", "0.045");
    model.param().set("ux_val", "0.55");
    model.param().set("uy_val", "0.0");
    model.param().set("lam_val", "0.45");
    model.param().set("use_dir", "1");
    model.param().set("dir_amp", "0.35");
    model.param().set("dir_osc", "0.0");
    model.param().set("dir_ph", "0.0");
    model.param().set("s1_amp", "0.0");
    model.param().set("s1_x", "-0.35");
    model.param().set("s1_y", "-0.25");
    model.param().set("s1_w", "0.045");
    model.param().set("s2_amp", "0.0");
    model.param().set("s2_x", "0.15");
    model.param().set("s2_y", "-0.48");
    model.param().set("s2_w", "0.042");
    model.param().set("shock_on", "0.0");
    model.param().set("u0_mode", "0");
    model.param().set("u0_shift", "0.0");

    model.component().create("comp1", true);
    model.component("comp1").geom().create("geom1", 2);
    model.component("comp1").geom("geom1").create("sq1", "Square");
    model.component("comp1").geom("geom1").feature("sq1").set("size", 2.0);
    model.component("comp1").geom("geom1").feature("sq1").set("pos", new double[]{-1.0, -1.0});
    model.component("comp1").geom("geom1").run();

    // Unstructured triangular FEM mesh (autoMeshSize 5 = Normal/Fine balance for crisp PDE contours)
    model.component("comp1").mesh().create("mesh1");
    model.component("comp1").mesh("mesh1").autoMeshSize(5);
    model.component("comp1").mesh("mesh1").run();

    // Coefficient Form PDE:
    //   da * du/dt + div(-c * grad(u)) + be . grad(u) + a * u = f
    model.component("comp1").physics().create("c", "CoefficientFormPDE", "geom1");
    model.component("comp1").physics("c").feature("cfeq1").set("da", "1");
    model.component("comp1").physics("c").feature("cfeq1").set("c", "D_val");
    model.component("comp1").physics("c").feature("cfeq1").set("be", new String[]{"ux_val", "uy_val"});
    model.component("comp1").physics("c").feature("cfeq1").set("a", "lam_val");

    // Smooth step activation for shockwave (avoid discontinuous time derivative in BDF)
    String srcExpr =
        "(s1_amp*exp(-((x-s1_x)^2+(y-s1_y)^2)/s1_w) + s2_amp*exp(-((x-s2_x)^2+(y-s2_y)^2)/s2_w))"
        + " * (1 - shock_on + shock_on*(0.08 + 0.92/(1 + exp(-60*(t - 0.10)))))";
    model.component("comp1").physics("c").feature("cfeq1").set("f", srcExpr);

    // Initial condition expression parameterized by u0_mode
    String initExpr =
        "if(u0_mode<0.5, 0.25*exp(-((x+0.65)^2)/0.35),"
        + " if(u0_mode<1.5, 0.15*exp(-((x+0.85)^2)/0.18),"
        + " if(u0_mode<2.5, 0.85/(1+exp(7.0*(x+0.65+u0_shift))), 0.0)))";
    model.component("comp1").physics("c").feature("init1").set("u", initExpr);

    // Left boundary (boundary 1): Weak/Robin-like flux or active Dirichlet depending on regime!
    // Use Flux/Source boundary with penalty stiffness for inlet regimes (use_dir=1), zero flux for interior source regimes (use_dir=0)
    model.component("comp1").physics("c").create("flux1", "FluxBoundary", 1);
    model.component("comp1").physics("c").feature("flux1").selection().set(new int[]{1});
    // Flux boundary: -n.(-c grad u) = g - q*u  -> when use_dir=1, big penalty q=40, g=40*u_in enforces u ≈ u_in smoothly!
    String uInExpr = "(dir_amp + dir_osc*sin(24*t + dir_ph))";
    model.component("comp1").physics("c").feature("flux1").set("q", "use_dir*40.0");
    model.component("comp1").physics("c").feature("flux1").set("g", "use_dir*40.0*" + uInExpr);

    // Time-dependent implicit BDF FEM study: 21 output timestamps from t=0.02 to t=0.52 (step 0.025)
    model.study().create("std1");
    model.study("std1").create("time", "Transient");
    model.study("std1").feature("time").set("tlist", "range(0.02, 0.025, 0.52)");

    // Run once to initialize dataset dset1
    model.study("std1").run();

    // Exporter 1: Exact 8-probe FEM shape-function evaluation
    model.result().export().create("probe_exp", "Data");
    model.result().export("probe_exp").set("data", "dset1");
    model.result().export("probe_exp").set("expr", new String[]{"u", "sqrt(ux^2+uy^2)", "ut"});
    model.result().export("probe_exp").set("location", "file");
    model.result().export("probe_exp").set("coordfilename", "comsol_probes_8xy.txt");
    model.result().export("probe_exp").set("filename", "tmp_probe.csv");

    // Exporter 2: Dense 33x33 grid snapshot at final time t=0.52 for FEM contour visualization
    model.result().export().create("grid_exp", "Data");
    model.result().export("grid_exp").set("data", "dset1");
    model.result().export("grid_exp").set("expr", new String[]{"u"});
    model.result().export("grid_exp").set("t", new String[]{"0.52"});
    model.result().export("grid_exp").set("location", "grid");
    model.result().export("grid_exp").set("gridx2", "range(-1.0, 0.0625, 1.0)");
    model.result().export("grid_exp").set("gridy2", "range(-1.0, 0.0625, 1.0)");

    Random rng = new Random(202605L);
    int runId = 0;

    PrintWriter masterOut = new PrintWriter(new BufferedWriter(new FileWriter("comsol_fem_180runs_probes.csv")));
    try {
      masterOut.println("% Source: Genuine COMSOL Multiphysics 5.4.0.225 Finite Element Method (FEM) Solver");
      masterOut.println("% TimeList: range(0.02, 0.025, 0.52) [21 timestamps x 3 channels (u, |grad u|, du/dt)]");
      masterOut.println("% Columns: run_id,regime_id,probe_id,u_scale,d_scale,x,y,v0,v1,...,v62");

      for (int reg = 0; reg < 6; reg++) {
        long regStart = System.currentTimeMillis();
        for (int r = 0; r < runsPerRegime; r++) {
          // r == 0 is the canonical nominal realization (saved as .mph + 33x33 grid CSV)
          double uScale = (r == 0) ? 1.0 : (0.82 + 0.36 * rng.nextDouble());
          double dScale = (r == 0) ? 1.0 : (0.82 + 0.36 * rng.nextDouble());
          double px = (r == 0) ? 0.0 : (-0.10 + 0.20 * rng.nextDouble());
          double py = (r == 0) ? 0.0 : (-0.10 + 0.20 * rng.nextDouble());
          double ph = (r == 0) ? 0.4 : (2.0 * Math.PI * rng.nextDouble());
          double ampScale = (r == 0) ? 1.0 : (0.90 + 0.20 * rng.nextDouble());

          // Reset regime-specific defaults
          double D = 0.045, ux = 0.55, uy = 0.0, lam = 0.45;
          double useDir = 0.0, dirAmp = 0.0, dirOsc = 0.0;
          double s1Amp = 0.0, s1x = -0.35, s1y = -0.25, s1w = 0.045;
          double s2Amp = 0.0, s2x = 0.15, s2y = -0.48, s2w = 0.042;
          double shockOn = 0.0, u0Mode = 3.0, u0Shift = 0.0;

          if (reg == 0) {
            // Era 1 (0): Steady Darcy Seepage
            ux = 0.55 * uScale; uy = 0.05 * (uScale - 1.0);
            D = 0.045 * dScale; lam = 0.45;
            useDir = 1.0; dirAmp = 0.35 * ampScale; dirOsc = 0.0;
            u0Mode = 0.0;
          } else if (reg == 1) {
            // Era 1 (1): Periodic Inlet Boundary Diffusion
            ux = 0.42 * uScale; uy = 0.0;
            D = 0.068 * dScale; lam = 0.18;
            useDir = 1.0; dirAmp = 0.55 * ampScale; dirOsc = 0.48 * ampScale;
            u0Mode = 1.0;
          } else if (reg == 2) {
            // Era 2 (2): Adsorption Breakthrough Front
            ux = 1.45 * uScale; uy = 0.12 * uScale;
            D = 0.024 * dScale; lam = 0.04;
            useDir = 1.0; dirAmp = 1.15 * ampScale; dirOsc = 0.0;
            u0Mode = 2.0; u0Shift = px * 0.5;
          } else if (reg == 3) {
            // Era 2 (3): Internal Crack Point-Leakage
            ux = 0.42 * uScale; uy = 0.36 * uScale;
            D = 0.040 * dScale; lam = 0.10;
            s1Amp = 3.2 * ampScale; s1x = -0.35 + px * 0.6; s1y = -0.25 + py * 0.6; s1w = 0.045;
          } else if (reg == 4) {
            // Era 3 (4): Dual-Source Plume Interference
            ux = 0.68 * uScale; uy = -0.32 * uScale;
            D = 0.032 * dScale; lam = 0.08;
            s1Amp = 2.6 * ampScale; s1x = -0.45 + px * 0.4; s1y = 0.48 + py * 0.4; s1w = 0.042;
            s2Amp = 2.6 * ampScale; s2x = 0.15 + px * 0.4; s2y = -0.48 + py * 0.4; s2w = 0.042;
          } else {
            // Era 3 (5): Barrier Breach Shockwave
            ux = -1.35 * uScale; uy = 0.85 * uScale;
            D = 0.026 * dScale; lam = 0.05;
            s1Amp = 4.2 * ampScale; s1x = 0.78; s1y = -0.52 + py * 0.5; s1w = 0.035;
            shockOn = 1.0;
          }

          model.param().set("D_val", String.format(Locale.US, "%.6f", D));
          model.param().set("ux_val", String.format(Locale.US, "%.6f", ux));
          model.param().set("uy_val", String.format(Locale.US, "%.6f", uy));
          model.param().set("lam_val", String.format(Locale.US, "%.6f", lam));
          model.param().set("use_dir", String.format(Locale.US, "%.1f", useDir));
          model.param().set("dir_amp", String.format(Locale.US, "%.6f", dirAmp));
          model.param().set("dir_osc", String.format(Locale.US, "%.6f", dirOsc));
          model.param().set("dir_ph", String.format(Locale.US, "%.6f", ph));
          model.param().set("s1_amp", String.format(Locale.US, "%.6f", s1Amp));
          model.param().set("s1_x", String.format(Locale.US, "%.6f", s1x));
          model.param().set("s1_y", String.format(Locale.US, "%.6f", s1y));
          model.param().set("s1_w", String.format(Locale.US, "%.6f", s1w));
          model.param().set("s2_amp", String.format(Locale.US, "%.6f", s2Amp));
          model.param().set("s2_x", String.format(Locale.US, "%.6f", s2x));
          model.param().set("s2_y", String.format(Locale.US, "%.6f", s2y));
          model.param().set("s2_w", String.format(Locale.US, "%.6f", s2w));
          model.param().set("shock_on", String.format(Locale.US, "%.1f", shockOn));
          model.param().set("u0_mode", String.format(Locale.US, "%.1f", u0Mode));
          model.param().set("u0_shift", String.format(Locale.US, "%.6f", u0Shift));

          model.study("std1").run();
          model.result().export("probe_exp").run();
          parseSingleRunExport("tmp_probe.csv", runId, reg, uScale, dScale, masterOut);

          if (r == 0) {
            // Save canonical openable .mph & dense 33x33 FEM contour CSV!
            model.result().export("grid_exp").set("filename", "comsol_grid_" + REGIME_NAMES[reg] + ".csv");
            model.result().export("grid_exp").run();
            model.save("comsol_" + REGIME_NAMES[reg] + ".mph");
          }
          runId++;
        }
        double regSec = (System.currentTimeMillis() - regStart) / 1000.0;
        System.out.printf(Locale.US, "  [Regime %d: %-30s] Solved %d FEM runs in %.1f s%n",
            reg, REGIME_NAMES[reg], runsPerRegime, regSec);
      }
    } finally {
      masterOut.close();
    }

    // Clean up temporary probe file before finishing
    new File("tmp_probe.csv").delete();
    double totSec = (System.currentTimeMillis() - tStart) / 1000.0;
    System.out.printf(Locale.US, "[COMSOL-FEM] ALL %d REAL COMSOL 5.4 FEM RUNS COMPLETE in %.1f s!%n", runId, totSec);
    ModelUtil.disconnect();
    System.exit(0);
  }
}
