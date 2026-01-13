# Generate PDF executive summary

import sys
from pathlib import Path
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib import colors

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Configuration
REPORTS_DIR = project_root / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

class ExecutiveSummaryGenerator:
    

    def __init__(self, output_filename="Mint_Mobile_Churn_Executive_Summary.pdf"):
        self.output_path = REPORTS_DIR / output_filename
        self.styles = getSampleStyleSheet()
        self.story = []

        # Custom styles
        self.title_style = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#2c3e50'),
            spaceAfter=12,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        )

        self.heading_style = ParagraphStyle(
            'CustomHeading',
            parent=self.styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#34495e'),
            spaceAfter=6,
            fontName='Helvetica-Bold'
        )

        self.body_style = ParagraphStyle(
            'CustomBody',
            parent=self.styles['BodyText'],
            fontSize=10,
            alignment=TA_JUSTIFY,
            spaceAfter=6
        )

    def add_title(self):
        title = Paragraph("Mint Mobile Customer Churn & Retention Analysis", self.title_style)
        subtitle = Paragraph(
            f"<i>Executive Summary | {datetime.now().strftime('%B %Y')}</i>",
            ParagraphStyle('Subtitle', parent=self.body_style, fontSize=10,
                           alignment=TA_CENTER, textColor=colors.grey)
        )

        self.story.append(title)
        self.story.append(subtitle)
        self.story.append(Spacer(1, 0.2*inch))

    def add_overview(self, churn_rate, total_customers, model_auc):
        heading = Paragraph("Project Overview", self.heading_style)
        self.story.append(heading)

        overview_text = f

        para = Paragraph(overview_text, self.body_style)
        self.story.append(para)
        self.story.append(Spacer(1, 0.15*inch))

    def add_key_statistics(self, stats_dict):
        heading = Paragraph("Key Statistics", self.heading_style)
        self.story.append(heading)

        # Create table
        data = [
            ['Metric', 'Value'],
            ['Overall Churn Rate', f"{stats_dict.get('churn_rate', 0):.1f}%"],
            ['Total Customers Analyzed', f"{stats_dict.get('total_customers', 0):,}"],
            ['Best Model Performance (AUC-ROC)', f"{stats_dict.get('model_auc', 0):.3f}"],
            ['High-Risk Customers Identified', f"{stats_dict.get('high_risk_customers', 0):,}"],
            ['Revenue at Risk', f"${stats_dict.get('revenue_at_risk', 0):,.0f}"],
        ]

        table = Table(data, colWidths=[3.5*inch, 2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495e')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('TOPPADDING', (0, 1), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
        ]))

        self.story.append(table)
        self.story.append(Spacer(1, 0.15*inch))

    def add_top_churn_drivers(self, drivers_list):
        heading = Paragraph("Top 5 Churn Drivers", self.heading_style)
        self.story.append(heading)

        for idx, driver in enumerate(drivers_list[:5], 1):
            text = f"<b>{idx}.</b> {driver}"
            para = Paragraph(text, self.body_style)
            self.story.append(para)

        self.story.append(Spacer(1, 0.15*inch))

    def add_recommendations(self, recommendations_list):
        heading = Paragraph("Top 5 Retention Recommendations", self.heading_style)
        self.story.append(heading)

        for idx, rec in enumerate(recommendations_list[:5], 1):
            text = f"<b>{idx}.</b> {rec}"
            para = Paragraph(text, self.body_style)
            self.story.append(para)

        self.story.append(Spacer(1, 0.15*inch))

    def add_business_impact(self, impact_dict):
        heading = Paragraph("Business Impact & ROI", self.heading_style)
        self.story.append(heading)

        impact_text = f

        para = Paragraph(impact_text, self.body_style)
        self.story.append(para)
        self.story.append(Spacer(1, 0.15*inch))

    def add_footer(self):
        footer_text = 

        footer_style = ParagraphStyle(
            'Footer',
            parent=self.body_style,
            fontSize=8,
            textColor=colors.grey,
            alignment=TA_CENTER
        )

        self.story.append(Spacer(1, 0.2*inch))
        para = Paragraph(footer_text, footer_style)
        self.story.append(para)

    def generate(self, data_dict):
        # Create PDF
        doc = SimpleDocTemplate(
            str(self.output_path),
            pagesize=letter,
            topMargin=0.5*inch,
            bottomMargin=0.5*inch,
            leftMargin=0.75*inch,
            rightMargin=0.75*inch
        )

        # Add all sections
        self.add_title()
        self.add_overview(
            data_dict.get('churn_rate', 0),
            data_dict.get('total_customers', 0),
            data_dict.get('model_auc', 0)
        )
        self.add_key_statistics(data_dict.get('statistics', {}))
        self.add_top_churn_drivers(data_dict.get('churn_drivers', []))
        self.add_recommendations(data_dict.get('recommendations', []))
        self.add_business_impact(data_dict.get('business_impact', {}))
        self.add_footer()

        # Build PDF
        doc.build(self.story)

        print(f"\n✓ Executive summary generated: {self.output_path}")
        return self.output_path

def main():
    
    print("\n" + "="*70)
    print("GENERATING EXECUTIVE SUMMARY")
    print("="*70 + "\n")

    # Sample data - replace with actual results
    data = {
        'churn_rate': 26.5,
        'total_customers': 7043,
        'model_auc': 0.847,
        'statistics': {
            'churn_rate': 26.5,
            'total_customers': 7043,
            'model_auc': 0.847,
            'high_risk_customers': 450,
            'revenue_at_risk': 850000
        },
        'churn_drivers': [
            'Month-to-month contract (highest churn risk)',
            'Tenure less than 12 months (early customer lifecycle)',
            'No online security services',
            'Fiber optic internet service',
            'Electronic check payment method'
        ],
        'recommendations': [
            'Convert month-to-month customers to annual contracts with incentives',
            'Implement proactive retention program for first-year customers',
            'Bundle online security services with internet plans',
            'Improve fiber optic service quality and customer communication',
            'Develop ML-based risk prediction system for real-time interventions'
        ],
        'business_impact': {
            'revenue_at_risk': 850000,
            'estimated_savings': 255000,
            'roi_percentage': 30.0,
            'customers_saved': 135
        }
    }

    # Generate report
    generator = ExecutiveSummaryGenerator()
    output_path = generator.generate(data)

    print("\n" + "="*70)
    print("EXECUTIVE SUMMARY COMPLETE")
    print("="*70)
    print(f"\nReport saved to: {output_path}")
    print("\nNote: Update the data in this script with actual analysis results")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
