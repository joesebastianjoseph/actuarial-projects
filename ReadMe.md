# Mortality Law Life Table (Excel)

Dynamic actuarial life-table and contingencies workbook supporting five parametric mortality laws:
- **Makeham** and **Gompertz**
- **Constant Force**
- **Uniform (De Moivre)** and **Generalized Uniform (Beta)**

## Workbook Structure
- **Inputs:** Interactive law selector, effective annual interest rate ($i$), starting age ($x_0$), radix ($l_{x_0}$), law parameters, and automated parameter-validity checks.
- **Life Table:** Dynamic rollforward across $x_0$ to $x_0 + 130$ computing survival/decrement metrics ($l_x, q_x, p_x, \mu_x, d_x$, curtate $e_x$), pure endowments (${}_5E_x, {}_{10}E_x, {}_{20}E_x$), whole-life and temporary annuities ($\ddot{a}_x, \ddot{a}_{x:10\rceil}, \ddot{a}_{x:20\rceil}$), and single/second-moment insurances ($A_x, {}^2A_x, A_{x:10\rceil}, A_{x:20\rceil}$).
- **Formulas:** Reference sheet summarizing force of mortality, survival formulas, parameter constraints, and recursive/equivalence identities.