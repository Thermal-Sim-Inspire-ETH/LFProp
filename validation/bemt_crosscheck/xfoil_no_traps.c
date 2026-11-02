/* Disable the distribution build's Fortran FPE traps, as in a normal
 * XFOIL build without -ffpe-trap. IEEE arithmetic remains unchanged.
 * Compile: gcc -shared -fPIC -o /tmp/lfprop_xfoil_fpe.so xfoil_no_traps.c
 * XFOIL convergence is assessed from saved polar rows, never log iterates.
 */
void _gfortran_set_fpe(int flags) { (void)flags; }
